from pathlib import Path
import cv2
import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from src.utils import MAPPING

WEIGHTS = Path(__file__).resolve().parents[1]/'runs/ssdlite-coco.pth'


def detector(dev):
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    return model.eval().to(dev)


def prepare(frame, dev):
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    return [torch.from_numpy(rgb).permute(2,0,1).to(dev).float()/255]


def select(result, threshold):
    labels = result['labels']
    mapping = labels.new_full((91,),-1)
    for k,v in MAPPING.items():
        mapping[k] = v
    ids = mapping[labels]
    keep = (ids >= 0) & (result['scores'] >= threshold)
    return dict(labels=ids[keep],scores=result['scores'][keep],boxes=result['boxes'][keep])
