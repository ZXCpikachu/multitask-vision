import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.ops import FeaturePyramidNetwork


class Head(nn.Sequential):
    def __init__(self, channels):
        super().__init__(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(128, channels, 1))


class DetectionHead(Head):
    def __init__(self):
        super().__init__(5)
        nn.init.constant_(self[-1].bias[:1], -4.595)

    def forward(self, x):
        out = super().forward(x)
        return out[:, :1], nn.functional.softplus(out[:, 1:])


class ClassificationHead(Head):
    pass


class MultiTaskDetector(nn.Module):
    def __init__(self, classes=5, pretrained=False):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.ModuleList([nn.Sequential(*list(net.children())[:6]),
                                       net.layer3, net.layer4])
        self.fpn = FeaturePyramidNetwork([128, 256, 512], 128)
        self.det = DetectionHead()
        self.cls = ClassificationHead(classes)

    def forward(self, x):
        features = {}
        for i, block in enumerate(self.backbone, 3):
            x = block(x)
            features[str(i)] = x
        return [(*self.det(f), self.cls(f)) for f in self.fpn(features).values()]
