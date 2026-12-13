import argparse
from pathlib import Path
import numpy as np
from src.utils import device, table, dump
from src.visualize import plt, finish
from video import stream


def benchmark(source,weights,backends,sizes,out,warmup=20,frames=100):
    rows = []
    out.mkdir(parents=True,exist_ok=True)
    for backend in backends:
        dev = str(device(backend))
        for size in sizes:
            records,peak = stream(source,weights,dev,size=size,logs=out/f'{dev}_{size}',
                                  warmup=warmup,limit=frames)
            if len(records)<frames:
                raise ValueError(f'Нужно минимум {warmup+frames} кадров')
            row = dict(device=dev,size=size,batch=1,warmup=warmup,frames=frames,
                       peak_mib=peak,source=str(source),weights=str(weights))
            for key in ['inference','e2e']:
                values = np.array([r[key+'_ms'] for r in records])
                row[key+'_median_ms'],row[key+'_p95_ms'] = np.percentile(values,[50,95])
                row[key+'_fps'] = 1000/values.mean()
            print(row,flush=True)
            rows.append(row)
            table(out/'benchmark.csv',rows)
            dump(out/'benchmark.json',rows)
    x = np.arange(len(rows))
    for offset,key in [(-.18,'inference'),(.18,'e2e')]:
        plt.bar(x+offset,[r[key+'_fps'] for r in rows],.36,label=key)
    plt.xticks(x,[f"{r['device']}\n{r['size']}" for r in rows])
    plt.ylabel('FPS')
    plt.legend()
    finish(out/'benchmark.png')
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Stream latency and throughput')
    p.add_argument('--source',required=True)
    p.add_argument('--weights',required=True)
    p.add_argument('--device',nargs='+',default=['auto'])
    p.add_argument('--sizes',nargs='+',type=int,default=[320,416,640])
    p.add_argument('--output',type=Path,default=Path('runs/benchmark'))
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--frames',type=int,default=100)
    a = p.parse_args()
    benchmark(a.source,a.weights,a.device,a.sizes,a.output,a.warmup,a.frames)
