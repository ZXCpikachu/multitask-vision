import torch
from torch.nn.functional import cross_entropy
from torchvision.ops import sigmoid_focal_loss, generalized_box_iou_loss
from .targets import flatten, assign, decode


def losses(outputs, targets, weights=(1, 2, 1), assigned=None):
    p, s, raw, d, logits = flatten(outputs)
    if assigned is None:
        o, boxes, labels, missing, total = zip(*(assign(p, s, t) for t in targets))
        o, boxes, labels = map(torch.stack, (o, boxes, labels))
    else:
        o, boxes, labels, missing, total = assigned
    keep, pos = o >= 0, o == 1
    obj = sigmoid_focal_loss(raw.squeeze(-1)[keep], o[keep], alpha=.25,
                             gamma=2, reduction='sum') / pos.sum().clamp(min=1)
    if pos.any():
        box = generalized_box_iou_loss(decode(p, s, d)[pos], boxes[pos],
                                        reduction='mean')
        cls = cross_entropy(logits[pos], labels[pos])
    else:
        box, cls = d.sum()*0, logits.sum()*0
    loss = sum(w*l for w, l in zip(weights, (obj, box, cls), strict=True))
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite loss')
    return loss, [loss.item(), obj.item(), box.item(), cls.item()], sum(missing), sum(total)
