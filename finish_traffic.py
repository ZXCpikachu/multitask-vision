"""Evaluate and demonstrate the custom COCO detector."""
import argparse
import json
import shutil
from pathlib import Path
import cv2
import torch
from src.utils import NAMES, table, dump
from evaluate import evaluate
from video import stream

out = Path('runs/traffic')
root = Path('data/coco')
weights = out/'detector.pt'


def export_weights():
    state = torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    torch.save({k:state[k] for k in ('model','mapping','names','epoch','config')},weights)
    for name in ('dataset_stats','train','val','test'):
        shutil.copyfile(root/f'{name}.json',out/f'{name}.json')
    print('Best epoch',state['epoch'],'validation AP',state['best'],flush=True)


def videos():
    summary = []
    for name in ['London','Cars','Tokyo']:
        folder = out/name
        path = folder/'result.mp4'
        source = Path('../traffic')/(name+'.mp4')
        if not source.exists():
            source = Path('samples')/(name+('.webm' if name=='Tokyo' else '.mp4'))
        stream(source,weights,'cuda',path,logs=folder,snapshots=True)
        data = [json.loads(row)['detections'] for row in (folder/'predictions.jsonl').read_text().splitlines()]
        cap = cv2.VideoCapture(str(path))
        frames = 0
        while cap.grab():
            frames += 1
        cap.release()
        assert frames==len(data) and frames>0
        counts = {label:sum(any(d['class_id']==i for d in frame) for frame in data)
                  for i,label in enumerate(NAMES)}
        summary.append(dict(video=name,frames=frames,with_detection=sum(map(bool,data)),**counts))
        print(summary[-1],flush=True)
        table(out/'videos.csv',summary)
        dump(out/'videos.json',summary)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    export_weights()
    evaluate(weights,root,'test',out/'test','cuda')
    videos()
