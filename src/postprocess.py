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
