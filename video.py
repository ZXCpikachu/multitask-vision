import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, sleep
import cv2
import torch
from src.utils import NAMES, device, load
from src.data import letterbox
from src.postprocess import predict, filter_duplicates


def pace(previous, fps, speed, stopped):
    """Wait only for the time left after processing, allowing live speed changes."""
    while previous is not None and not stopped():
        factor = speed()
        if factor <= 0:
            break
        remaining = previous + 1/(fps*factor) - perf_counter()
        if remaining <= 0:
            break
        sleep(min(.01, remaining))
    return perf_counter()


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def draw(frame, detections):
    counts = [0]*len(NAMES)
    for d in detections:
        k = d['class_id']
        counts[k] += 1
        x,y,r,b = map(round,d['bbox'])
        color = [(70,220,150),(255,170,75),(60,210,255),(235,100,205),(90,110,255)][k]
        cv2.rectangle(frame,(x,y),(r,b),color,2)
        cv2.putText(frame,f"{NAMES[k]} {d['score']:.2f}",(x,max(18,y-5)),0,.55,color,2)
    return counts


@torch.inference_mode()
def stream(source, weights, backend='auto', output=None, display=False, threshold=.35,
           logs=Path('runs/video'), callback=None, stopped=lambda:False,
           size=None, warmup=0, limit=None, snapshots=False, deduplicate=False, speed=None):
    dev = device(backend)
    reference_mode = str(weights) == 'ssdlite'
    if reference_mode:
        from src import reference
        model = reference.detector(dev)
    else:
        model,state = load(weights,dev)
        size = size or state['config']['size']
        del state
    camera = str(source).isdigit()
    if output and not camera and Path(source).resolve()==Path(output).resolve():
        raise ValueError('Выберите другой файл для записи')
    logs = Path(logs)
    logs.mkdir(parents=True,exist_ok=True)
    records = []
    with ExitStack() as stack:
        cap = cv2.VideoCapture(int(source) if camera else str(source))
        stack.callback(cap.release)
        if not cap.isOpened():
            raise IOError(f'Источник недоступен: {source}')
        if display:
            stack.callback(cv2.destroyAllWindows)
        pred = stack.enter_context((logs/'predictions.jsonl').open('w'))
        times = stack.enter_context((logs/'timing.jsonl').open('w'))
        writer = None
        previous = None
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < source_fps < 10000:
            source_fps = 25
        i = 0
        while not stopped() and (limit is None or i < warmup+limit):
            sync(dev)
            if i == warmup and dev.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(dev)
            start = perf_counter()
            ok, frame = cap.read()
            if not ok:
                if i == 0 or camera:
                    raise IOError('Нет кадров от источника')
                break
            if reference_mode:
                tensor = reference.prepare(frame,dev)
            else:
                image,_,meta = letterbox(frame,size)
                tensor = image[None].to(dev)
            sync(dev)
            t0 = perf_counter()
            out = model(tensor)
            sync(dev)
            t1 = perf_counter()
            score = threshold() if callable(threshold) else threshold
            result = reference.select(out[0],score) if reference_mode else predict(out,[meta],score)[0]
            detections = [dict(bbox=b,class_id=l,score=v) for b,l,v in
                          zip(*(result[k].tolist() for k in ('boxes','labels','scores')))]
            if deduplicate:
                detections = filter_duplicates(detections)
            counts = draw(frame,detections)
            if reference_mode:
                cv2.putText(frame,'SSDLite COCO',(14,28),0,.7,(80,240,240),2)
            sync(dev)
            end = perf_counter()
            fps = 1/(end-start)
            cv2.putText(frame,f'{dev.type.upper()}  {fps:.1f} FPS',(14,frame.shape[0]-15),
                        0,.62,(240,240,240),2)
            if i >= warmup:
                record = dict(frame_id=i,inference_ms=1000*(t1-t0),e2e_ms=1000*(end-start))
                records.append(record)
                times.write(json.dumps(record)+'\n')
                pred.write(json.dumps(dict(frame_id=i,detections=detections))+'\n')
            if snapshots and i in (1,30,90):
                (logs/'frames').mkdir(exist_ok=True)
                cv2.imwrite(str(logs/'frames'/f'{i:04}.png'),frame)
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True,exist_ok=True)
                    writer = cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),
                                             source_fps,frame.shape[1::-1])
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise IOError('Ошибка записи MP4')
                writer.write(frame)
            if speed is not None and not camera:
                previous = pace(previous,source_fps,speed,stopped)
                if stopped():
                    break
            if callback:
                callback(frame,counts,fps)
            if display:
                cv2.imshow('MultiTask',frame)
                if cv2.waitKey(1) & 255 in (27,113):
                    break
            i += 1
    peak = torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None
    return records, peak


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Sequential camera or file inference')
    p.add_argument('--source',default='0')
    p.add_argument('--weights',required=True)
    p.add_argument('--device',default='auto',choices=['auto','cuda','cpu'])
    p.add_argument('--output')
    p.add_argument('--logs',default='runs/video')
    p.add_argument('--threshold',type=float,default=.35)
    p.add_argument('--no-display',action='store_true')
    p.add_argument('--snapshots',action='store_true')
    p.add_argument('--deduplicate',action='store_true')
    a = p.parse_args()
    rows,_ = stream(a.source,a.weights,a.device,a.output,not a.no_display,a.threshold,
                    a.logs,snapshots=a.snapshots,deduplicate=a.deduplicate)
    print(len(rows),'frames')
