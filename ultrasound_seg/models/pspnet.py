from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import ResNetEncoder


class PyramidPoolingModule(nn.Module):
    def __init__(self, in_channels: int, reduction_dim: int = 512, bins: Sequence[int] = (1, 2, 3, 6)) -> None:
        super().__init__()
        self.paths = nn.ModuleList()
        for bin_size in bins:
            self.paths.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(bin_size),
                    nn.Conv2d(in_channels, reduction_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(reduction_dim),
                    nn.ReLU(inplace=True),
                )
            )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels + len(bins) * reduction_dim, reduction_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(reduction_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):
        h, w = x.shape[2:]
        pyramids = [x]
        for path in self.paths:
            pyramids.append(F.interpolate(path(x), size=(h, w), mode="bilinear", align_corners=False))
        out = torch.cat(pyramids, dim=1)
        return self.bottleneck(out)


class ResNetPSPNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        encoder_name: str = "resnet50",
        pretrained: bool = True,
        bins: Sequence[int] = (1, 2, 3, 6),
    ) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(name=encoder_name, pretrained=pretrained)
        ppm_in_channels = self.encoder.out_channels[-1]
        self.ppm = PyramidPoolingModule(ppm_in_channels, reduction_dim=512, bins=bins)
        self.classifier = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )
        aux_in = self.encoder.out_channels[-2]
        self.aux_head = nn.Sequential(
            nn.Conv2d(aux_in, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x):
        input_size = x.shape[2:]  # 記錄原始輸入尺寸 (H, W)
        feats = self.encoder(x)
        x = feats[-1]  # layer4 輸出: 512x512 -> 16x16 (1/32)
        aux = feats[-2]  # layer3 輸出: 512x512 -> 32x32 (1/16)

        x = self.ppm(x)
        x = self.classifier(x)
        # 上採樣到原始輸入尺寸，確保與 mask 尺寸一致
        x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)

        aux_out = self.aux_head(aux)
        # aux 也需要上採樣到原始尺寸
        aux_out = F.interpolate(aux_out, size=input_size, mode="bilinear", align_corners=False)
        return x, aux_out


