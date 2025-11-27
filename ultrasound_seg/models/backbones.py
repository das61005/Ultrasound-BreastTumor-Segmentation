from __future__ import annotations

from typing import Dict, List, Tuple

import torch.nn as nn
from torchvision import models


_RESNET_CONFIG = {
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1, [64, 64, 128, 256, 512]),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, [64, 256, 512, 1024, 2048]),
    "resnet101": (models.resnet101, models.ResNet101_Weights.IMAGENET1K_V2, [64, 256, 512, 1024, 2048]),
}


class ResNetEncoder(nn.Module):
    def __init__(self, name: str = "resnet50", pretrained: bool = True) -> None:
        super().__init__()
        if name not in _RESNET_CONFIG:
            raise ValueError(f"Unsupported encoder {name}. 可用: {list(_RESNET_CONFIG)}")
        builder, weight_enum, channels = _RESNET_CONFIG[name]
        weights = weight_enum if pretrained else None
        backbone = builder(weights=weights)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
        )
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.out_channels = channels

        # keep reference for freezing if needed
        self._backbone = backbone

    def forward(self, x):
        features: List = []
        x = self.stem(x)
        features.append(x)  # 1/2
        x = self.maxpool(x)
        x = self.layer1(x)
        features.append(x)  # 1/4
        x = self.layer2(x)
        features.append(x)  # 1/8
        x = self.layer3(x)
        features.append(x)  # 1/16
        x = self.layer4(x)
        features.append(x)  # 1/32
        return features


