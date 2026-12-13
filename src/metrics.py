import numpy as np
import torch
from torchvision.ops import box_iou, box_area
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from .utils import NAMES


def match(pred, gt, aware=True, threshold=.35):
    """Match normal GT once, crowd repeatedly by intersection / detection area."""
    b, g = pred['boxes'], gt['boxes']
    overlap = box_iou(b, g)
    inter = (torch.minimum(b[:,None,2:],g[:,2:]) -
             torch.maximum(b[:,None,:2],g[:,:2])).clamp(min=0).prod(2)
    ioa = inter / box_area(b)[:,None].clamp(min=1e-8)
    crowd = gt['iscrowd'].bool()
    used = torch.zeros_like(crowd)
    pairs, fp = [], 0
    for i in pred['scores'].argsort(descending=True, stable=True):
        if float(pred['scores'][i]) < threshold:
            break
        label = pred['labels'][i]
        same = gt['labels'] == label if aware else torch.ones_like(crowd)
        valid = same & ~used & ~crowd & (overlap[i] >= .5)
        if valid.any():
            j = overlap[i].masked_fill(~valid, -1).argmax()
            used[j] = True
            pairs.append((int(gt['labels'][j]), int(label)))
        elif not (same & crowd & (ioa[i] >= .5)).any():
            fp += 1
    return pairs, fp, int((~used & ~crowd).sum())


class Metrics:
    def __init__(self, threshold=.35):
        self.ap = MeanAveragePrecision(iou_type='bbox', class_metrics=True,
                                       extended_summary=True, backend='pycocotools')
        self.threshold = threshold
        self.tp = self.fp = self.fn = 0
        self.cm = np.zeros((len(NAMES),len(NAMES)), dtype=int)

    def update(self, preds, targets):
        preds = [{k:v.detach().cpu() for k,v in p.items()} for p in preds]
        self.ap.update(preds, list(targets))
        for p,t in zip(preds,targets):
            pairs, fp, fn = match(p,t,True,self.threshold)
            self.tp += len(pairs)
            self.fp += fp
            self.fn += fn
            for i,j in match(p,t,False,self.threshold)[0]:
                self.cm[i,j] += 1

    def compute(self):
        r = self.ap.compute()
        tp, fp, fn = self.tp, self.fp, self.fn
        cm = self.cm
        denom = cm.sum(0)+cm.sum(1)
        valid = denom > 0
        result = dict(map=float(r['map']), ap50=float(r['map_50']), threshold=self.threshold,
                      tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp,1),
                      recall=tp/max(tp+fn,1), f1=2*tp/max(2*tp+fp+fn,1),
                      coverage=float(cm.sum()/max(tp+fn,1)),
                      accuracy=float(cm.trace()/cm.sum()) if cm.sum() else None,
                      macro_f1=float((2*cm.diagonal()[valid]/denom[valid]).mean()) if valid.any() else None)
        curves = {}
        for i,(label,ap) in enumerate(zip(r['classes'].reshape(-1),r['map_per_class'].reshape(-1))):
            name = NAMES[int(label)]
            result['ap_'+name] = float(ap)
            curve = r['precision'][0,:,i,0,-1]
            if (curve >= 0).any():
                curves[name] = curve.tolist()
        return result, cm, curves
