"""Run selected COCO experiments and export their status separately from software fixtures."""
import argparse
import json
import shutil
from pathlib import Path
import torch
import yaml
from train import train
from evaluate import evaluate
from benchmark import benchmark
from video import stream
from src.utils import table, dump


def run(args):
    out, root = args.output, args.data_root
    out.mkdir(parents=True,exist_ok=True)
    base = yaml.safe_load(args.config.read_text())
    base.update(device=args.device,size=416,obj=1.,box=2.,cls=1.,pretrained=False)
    weights = out/'base'/'best.pt'
    status = out/'status.json'
    rows = json.loads(status.read_text(encoding='utf8')) if status.exists() else {}
    stats = root/'dataset_stats.json'
    ready = stats.exists() and json.loads(stats.read_text(encoding='utf8'))['dataset']=='COCO2017'
    if ready:
        shutil.copyfile(stats,out/'dataset_stats.json')
    else:
        dump(out/'dataset_stats.json',dict(status='not_run',reason='COCO manifests missing'))
    for key in ['E1','E2_box1','E2_box4','E3_random','E3_imagenet','E4_320','E4_416','E4_640',
                'E5_cpu','E5_cuda','E6_normal','E6_low']:
        rows.setdefault(key,dict(experiment=key,status='not_run'))

    def save():
        dump(status,rows)
        table(out/'experiments.csv',list(rows.values()))
        results = [r for r in rows.values() if 'map' in r]
        table(out/'metrics.csv',results or [dict(status='not_run')])
        lines = ['# COCO 2017 · протокол','',
                 'Подробные конфигурации, метрики, кривые и журналы находятся в каталогах запусков.',
                 'Для E4 меняется только разрешение входа. Для E6 нет GT, качество не вычисляется.','',
                 '| Опыт | Статус | mAP | FPS полного цикла | Каталог / причина |',
                 '|---|---|---|---|---|']
        for k,r in rows.items():
            lines.append(f"| {k} | {r['status']} | {r.get('map','—')} | {r.get('e2e_fps','—')} | {r.get('path',r.get('reason','—'))} |")
        (out/'report.md').write_text('\n'.join(lines),encoding='utf8')
        print('\n'.join(lines))

    def done(key,path,**metrics):
        rows[key] = dict(experiment=key,status='completed',path=str(path),**metrics)
        save()

    try:
        for exp in args.run:
            if not ready:
                print('COCO 2017 not_run')
                break
            if exp in ('E1','E2','E3'):
                variants = {'E1':[('E1','base',{})],
                            'E2':[('E2_box'+str(v),'box'+str(v),dict(box=float(v))) for v in (1,4)],
                            'E3':[('E3_imagenet','imagenet',dict(pretrained=True))]}
                if exp=='E3':
                    if not weights.exists():
                        train(base,root,out/'base')
                    done('E3_random',out/'base',**evaluate(weights,root,'test',out/'base/test',args.device))
                for key,name,overrides in variants[exp]:
                    path = out/name
                    train(base|overrides,root,path)
                    done(key,path,**evaluate(path/'best.pt',root,'test',path/'test',args.device))
            elif not weights.exists():
                print('Run E1 first')
            elif exp=='E4':
                for size in (320,416,640):
                    path = out/f'scale_{size}'
                    done(f'E4_{size}',path,**evaluate(weights,root,'test',path,args.device,size))
            elif exp=='E5' and args.source:
                devices = ['cpu','cuda'] if torch.cuda.is_available() else ['cpu']
                for result in benchmark(args.source,weights,devices,[416],out/'speed'):
                    done('E5_'+result['device'],out/'speed',**result)
            elif exp=='E6' and args.light:
                key = 'E6_'+args.light
                path = out/key
                records,_ = stream(args.source or '0',weights,args.device,path/'camera.mp4',
                                   True,logs=path,snapshots=True,limit=args.frames)
                done(key,path,frames=len(records),quality='no_gt')
    finally:
        save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',nargs='+',choices=['E1','E2','E3','E4','E5','E6'],default=[])
    p.add_argument('--config',type=Path,default=Path('configs/base.yaml'))
    p.add_argument('--output',type=Path,default=Path('runs/coco'))
    p.add_argument('--data-root',type=Path,default=Path('data/coco'))
    p.add_argument('--device',default='auto')
    p.add_argument('--source')
    p.add_argument('--light',choices=['normal','low'])
    p.add_argument('--frames',type=int,default=300)
    run(p.parse_args())
