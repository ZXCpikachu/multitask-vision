import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import Images, collate
from .losses import losses
from .metrics import Metrics
from .postprocess import predict


def loader(root, split, cfg, train=False):
    return DataLoader(Images(root,split,cfg['size'], train), batch_size=cfg['batch'],
                      shuffle=train, num_workers=cfg['workers'], collate_fn=collate)


def epoch(model, batches, cfg, dev, optimizer=None, scaler=None, threshold=.35):
    train = optimizer is not None
    model.train(train)
    metric = None if train else Metrics(threshold)
    sums = np.zeros(4)
    missed = count = 0
    for images, targets, metas, original in batches:
        images = images.to(dev)
        targets = [{k:v.to(dev) for k,v in t.items()} for t in targets]
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            with torch.autocast(dev.type,enabled=train and scaler.is_enabled()):
                outputs = model(images)
            loss, parts, missing, total = losses(outputs, targets,
                                                [cfg[k] for k in ('obj','box','cls')])
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
            else:
                metric.update(predict(outputs,metas,.001), original)
        sums += parts
        missed += missing
        count += total
    stats = dict(zip(['loss','obj','box','cls'],(sums/len(batches)).tolist()))
    stats['missed_gt'] = missed/max(1,count)
    return stats, None if train else metric.compute()
