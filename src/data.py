import json
import random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


def letterbox(frame, size, boxes=None):
    h, w = frame.shape[:2]
    r = size / max(w, h)
    nw, nh = max(1, round(w*r)), max(1, round(h*r))
    x, y = (size-nw)//2, (size-nh)//2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[y:y+nh, x:x+nw] = cv2.resize(frame, (nw, nh))
    image = (canvas[:, :, ::-1].astype(np.float32)/255 - MEAN)/STD
    sx, sy = nw/w, nh/h
    if boxes is not None:
        boxes = boxes*boxes.new_tensor([sx, sy, sx, sy])+boxes.new_tensor([x, y, x, y])
    return torch.from_numpy(image).permute(2, 0, 1).contiguous(), boxes, (w,h,sx,sy,x,y)


class Images(Dataset):
    def __init__(self, root, split, size, augment=False):
        self.root, self.size, self.augment = Path(root), size, augment
        self.rows = json.loads((self.root/f'{split}.json').read_text(encoding='utf8'))
        if not self.rows:
            raise ValueError('Empty split: '+split)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        frame = cv2.imread(str(self.root/row['file']))
        if frame is None:
            raise FileNotFoundError(row['file'])
        ann = row['annotations']
        target = {key: torch.tensor([a[key] for a in ann], dtype=torch.long)
                  for key in ('labels','iscrowd','ids')}
        boxes = torch.tensor([a['box'] for a in ann], dtype=torch.float32).reshape(-1,4)
        if self.augment:
            if random.random() < .5:
                frame = cv2.flip(frame, 1)
                boxes[:, ::2] = frame.shape[1]-boxes[:, [2,0]]
            frame = cv2.convertScaleAbs(frame, alpha=random.uniform(.85,1.15))
        image, target['boxes'], meta = letterbox(frame, self.size, boxes)
        return image, target, meta, dict(target, boxes=boxes)


def collate(batch):
    images, targets, metas, original = zip(*batch)
    return torch.stack(images), targets, metas, original
