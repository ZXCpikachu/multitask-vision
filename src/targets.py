import torch


def flatten(outputs):
    points, strides = [], []
    for stride, (obj, _, _) in zip((8, 16, 32), outputs, strict=True):
        h, w = obj.shape[-2:]
        y, x = torch.meshgrid(torch.arange(h, device=obj.device),
                              torch.arange(w, device=obj.device), indexing='ij')
        points.append((torch.stack([x, y], -1).reshape(-1, 2) + .5) * stride)
        strides.append(points[-1].new_full((h*w,), stride))
    fields = [torch.cat([v.flatten(2).transpose(1, 2) for v in group], 1).float()
              for group in zip(*outputs)]
    return torch.cat(points), torch.cat(strides), *fields


def decode(p, s, d):
    delta = d * s[:, None]
    return torch.cat((p - delta[..., :2], p + delta[..., 2:]), -1)


def assign(p, s, target):
    boxes = target['boxes']
    n = len(p)
    obj = p.new_zeros(n)
    labels = s.new_zeros(n, dtype=torch.long)
    matched = p.new_zeros(n, 4)
    if not len(boxes):
        return obj, matched, labels, 0, 0
    order = target['ids'].argsort()
    boxes = boxes[order]
    crowd = target['iscrowd'][order].bool()
    a, b = boxes.chunk(2, 1)
    dist = torch.cat((p[:, None]-a, b-p[:, None]), 2)
    inside = dist.amin(2) >= 0
    obj[(inside & crowd).any(1)] = -1
    center = (p[:, None]-(a+b)/2).abs().amax(2) <= 1.5*s[:, None]
    m = dist.amax(2)
    step = s[:, None]
    level = (((step == 8) & (m <= 64)) |
             ((step == 16) & (m > 64) & (m <= 128)) |
             ((step == 32) & (m > 128)))
    valid = inside & center & level & ~crowd
    area = (b-a).prod(1).expand(n, -1).masked_fill(~valid, torch.inf)
    best, idx = area.min(1)
    pos = best.isfinite()
    obj[pos] = 1
    matched = boxes[idx]
    labels = target['labels'][order[idx]]
    total = int((~crowd).sum())
    return obj, matched, labels, total-len(idx[pos].unique()), total
