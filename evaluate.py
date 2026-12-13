import argparse
from pathlib import Path
from src.engine import loader, epoch
from src.utils import device, load, dump
from src.visualize import export


def evaluate(weights,root,split,out,backend='auto',size=None,threshold=.35):
    dev = device(backend)
    model,state = load(weights,dev)
    cfg = state['config'].copy()
    del state
    cfg['size'] = size or cfg['size']
    stats,(results,cm,curves) = epoch(model,loader(root,split,cfg),cfg,dev,threshold=threshold)
    results.update(stats)
    export(out,results,cm,curves)
    dump(out/'evaluation.json',dict(config=cfg,device=str(dev),weights=str(weights),split=split))
    print(results)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='COCO bbox evaluation')
    p.add_argument('--weights',required=True)
    p.add_argument('--data-root',default='data/coco')
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--output',type=Path,default=Path('runs/base/test'))
    p.add_argument('--device',default='auto')
    p.add_argument('--size',type=int)
    p.add_argument('--threshold',type=float,default=.35)
    a = p.parse_args()
    evaluate(a.weights,a.data_root,a.split,a.output,a.device,a.size,a.threshold)
