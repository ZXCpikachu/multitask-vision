import torch
from torchvision.ops import batched_nms
from .targets import flatten, decode


def inverse(boxes, meta):
    w, h, sx, sy, x, y = meta
    b = (boxes - boxes.new_tensor([x, y, x, y])) / boxes.new_tensor([sx, sy, sx, sy])
    b[:, ::2].clamp_(0, w)
    b[:, 1::2].clamp_(0, h)
    return b


def suppress(b, scores, labels, threshold=.35):
    idx = torch.where((b[:, 2:] > b[:, :2]).all(1) & (scores >= threshold))[0]
    idx = idx[scores[idx].topk(min(1000, len(idx))).indices]
    idx = idx[batched_nms(b[idx], scores[idx], labels[idx], .5)[:100]]
    return dict(boxes=b[idx], scores=scores[idx], labels=labels[idx])


def predict(outputs, metas, threshold=.35):
    p, s, o, d, c = flatten(outputs)
    prob, labels = c.softmax(-1).max(-1)
    scores = prob * o.squeeze(-1).sigmoid()
    return [suppress(inverse(b, m), v, l, threshold)
            for b, m, v, l in zip(decode(p, s, d), metas, scores, labels, strict=True)]


def filter_duplicates(detections):
    """Extra display filtering after standard NMS. Keep distinct classes separate."""
    def area(d):
        x,y,r,b = d['bbox']
        return (r-x)*(b-y)

    def conflict(a,b):
        if a['class_id'] != b['class_id']:
            return False
        x,y,r,t = a['bbox']
        u,v,w,h = b['bbox']
        intersection = max(0,min(r,w)-max(x,u))*max(0,min(t,h)-max(y,v))
        if not intersection:
            return False
        small,large = sorted((area(a),area(b)))
        iou = intersection/(large+small-intersection)
        if a['class_id'] in (2,3,4):
            return iou >= .30 or intersection >= .72*small
        return iou >= .45 or (intersection >= .90*small and small >= .45*large)

    # Prefer the whole vehicle when several smaller predictions have similar scores.
    def priority(d):
        if d['class_id'] not in (2,3,4):
            return d['score']
        nested = sum(area(other)<area(d)*.65 and conflict(d,other) for other in detections)
        return d['score'] + min(.16,.055*nested)

    kept = []
    for d in sorted(detections,key=priority,reverse=True):
        if not any(conflict(d,k) for k in kept):
            kept.append(d)
    return sorted(kept,key=lambda d:d['score'],reverse=True)
