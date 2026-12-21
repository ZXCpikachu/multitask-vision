import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import Images, collate
from .losses import losses
from .targets import assign, flatten
from concurrent.futures import ThreadPoolExecutor


def prepared(batches, size):
    shapes = [(torch.empty(1,1,size//s,size//s),)*3 for s in (8,16,32)]
    points, strides, *_ = flatten(shapes)
    def fetch(ids):
        images, targets, metas, original = collate([batches.dataset[i] for i in ids])
        o,b,l,m,t = zip(*(assign(points,strides,item) for item in targets))
        return images, targets, metas, original, (torch.stack(o),torch.stack(b),torch.stack(l),m,t)
    with ThreadPoolExecutor(max_workers=1) as pool:
        indices = iter(batches.batch_sampler)
        job = pool.submit(fetch,next(indices))
        for ids in indices:
            current = job.result()
            job = pool.submit(fetch,ids)
            yield current
        yield job.result()

from .metrics import Metrics
from .postprocess import predict


def loader(root, split, cfg, train=False):
    return DataLoader(Images(root,split,cfg['size'], train), batch_size=cfg['batch'],
                      shuffle=train, num_workers=cfg['workers'], collate_fn=collate)


def epoch(model, batches, cfg, dev, optimizer=None, scaler=None, threshold=.35, ema=None):
    train = optimizer is not None
    model.train(train)
    metric = None if train else Metrics(threshold)
    sums = np.zeros(4)
    missed = count = 0
    fast = cfg.get('prefetch_targets',False)
    stream = prepared(batches,cfg['size']) if fast else ((*batch,None) for batch in batches)
    for step,(images, targets, metas, original, assigned) in enumerate(stream,1):
        if fast and step%50==0:
            print('train' if train else 'val',step,len(batches),sums[0]/(step-1),flush=True)
        images = images.to(dev)
        if fast:
            assigned = tuple(x.to(dev) if torch.is_tensor(x) else x for x in assigned)
            images = images.contiguous(memory_format=torch.channels_last)
        else:
            targets = [{k:v.to(dev) for k,v in t.items()} for t in targets]
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            with torch.autocast(dev.type,enabled=train and scaler.is_enabled(),dtype=torch.bfloat16 if fast else torch.float16):
                outputs = model(images)
            loss, parts, missing, total = losses(outputs, targets,
                                                [cfg[k] for k in ('obj','box','cls')],assigned)
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True)
                if ema is None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    stepped = False
                    def mark(*_):
                        nonlocal stepped
                        stepped = True
                    hook = optimizer.register_step_post_hook(mark)
                    try:
                        scaler.step(optimizer)
                    finally:
                        hook.remove()
                    scaler.update()
                    if stepped:
                        ema.update(model)
            else:
                metric.update(predict(outputs,metas,.001), original)
        sums += parts
        missed += missing
        count += total
    stats = dict(zip(['loss','obj','box','cls'],(sums/len(batches)).tolist()))
    stats['missed_gt'] = missed/max(1,count)
    return stats, None if train else metric.compute()

