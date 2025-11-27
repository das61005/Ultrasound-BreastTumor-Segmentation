from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import ResNetEncoder


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.skip_channels = skip_channels
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        if skip is not None:
            target_size = skip.shape[2:]
        else:
            target_size = (x.shape[2] * 2, x.shape[3] * 2)
        x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        elif self.skip_channels > 0:
            zeros = torch.zeros(
                x.shape[0],
                self.skip_channels,
                x.shape[2],
                x.shape[3],
                device=x.device,
                dtype=x.dtype,
            )
            x = torch.cat([x, zeros], dim=1)
        x = self.activation(self.bn1(self.conv1(x)))
        x = self.activation(self.bn2(self.conv2(x)))
        return x


class ResNetUNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        encoder_name: str = "resnet50",
        pretrained: bool = True,
        decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
    ) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(name=encoder_name, pretrained=pretrained)

        encoder_channels = self.encoder.out_channels[::-1]  # deepest first
        decoder_channels = list(decoder_channels)
        blocks = []
        in_ch = encoder_channels[0]
        for idx, out_ch in enumerate(decoder_channels):
            skip_ch = encoder_channels[idx + 1] if idx + 1 < len(encoder_channels) else 0
            blocks.append(DecoderBlock(in_ch, skip_ch, out_ch))
            in_ch = out_ch
        self.decoder = nn.ModuleList(blocks)
        self.head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]
        feats = self.encoder(x)
        x = feats[-1]
        skips = feats[:-1][::-1]
        for idx, decoder in enumerate(self.decoder):
            skip = skips[idx] if idx < len(skips) else None
            x = decoder(x, skip)
        if x.shape[2:] != input_size:
            x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return self.head(x)


