from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from segment_anything import sam_model_registry
except ImportError:  # pragma: no cover
    sam_model_registry = None


class ChannelAttention(nn.Module):
    """Channel Attention Module"""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out) * x


class DecoderBlock(nn.Module):
    """改進的解碼器塊，帶有殘差連接和注意力機制"""
    def __init__(self, in_channels, out_channels, use_attention=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # 殘差連接（如果通道數不同）
        self.shortcut = None
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        
        # 通道注意力
        self.use_attention = use_attention
        if use_attention:
            self.attention = ChannelAttention(out_channels)
        
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.shortcut:
            residual = self.shortcut(x)
        out += residual
        out = self.relu(out)
        
        if self.use_attention:
            out = self.attention(out)
        
        return out


class SAMAdapter(nn.Module):
    """
    改進的 SAM adapter，適用於多類別語義分割。
    使用更強的解碼器，包含殘差連接、通道注意力，以及更好的特徵融合。
    """
    
    def __init__(
        self,
        num_classes: int,
        checkpoint: str,
        model_type: str = "vit_b",
        freeze_image_encoder: bool = True,
    ) -> None:
        super().__init__()
        if sam_model_registry is None:
            raise ImportError("segment-anything 套件未安裝，無法建構 SAM 模型")
        if model_type not in sam_model_registry:
            raise ValueError(f"SAM model_type {model_type} 不存在")

        self.sam = sam_model_registry[model_type](checkpoint=checkpoint)
        if freeze_image_encoder:
            for p in self.sam.image_encoder.parameters():
                p.requires_grad = False

        embed_dim = self.sam.prompt_encoder.embed_dim  # 通常是 256
        
        # 初始特徵擴展層
        self.feature_expand = nn.Sequential(
            nn.Conv2d(embed_dim, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        
        # 改進的解碼器：使用 DecoderBlock 和更好的特徵融合
        self.decoder = nn.ModuleList([
            # Decoder Block 1: 64x64 -> 128x128
            DecoderBlock(512, 256, use_attention=True),
            # Decoder Block 2: 128x128 -> 256x256
            DecoderBlock(256, 128, use_attention=True),
            # Decoder Block 3: 256x256 -> 512x512
            DecoderBlock(128, 64, use_attention=True),
        ])
        
        # 多尺度特徵融合
        self.fusion = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),  # 輕微的 dropout 防止過擬合
        )
        
        # 最終分類層
        self.classifier = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化權重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        original_size = x.shape[2:]
        
        # Resize 到 1024x1024 以符合 SAM encoder 要求
        if original_size != (1024, 1024):
            x_resized = F.interpolate(x, size=(1024, 1024), mode='bilinear', align_corners=False)
        else:
            x_resized = x
        
        # 通過 SAM encoder（輸出是 64x64）
        image_embeddings = self.sam.image_encoder(x_resized)  # [B, 256, 64, 64]
        
        # 特徵擴展
        x = self.feature_expand(image_embeddings)  # [B, 512, 64, 64]
        
        # 通過解碼器（逐步上採樣）
        for i, decoder_block in enumerate(self.decoder):
            x = decoder_block(x)
            # 每次上採樣 2 倍
            if i < len(self.decoder) - 1:  # 除了最後一個 block
                x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        # 如果還需要上採樣到 1024x1024
        if x.shape[2:] != (1024, 1024):
            x = F.interpolate(x, size=(1024, 1024), mode='bilinear', align_corners=False)
        
        # 多尺度特徵融合
        x = self.fusion(x)
        
        # 最終分類
        logits = self.classifier(x)
        
        # Resize 回原始尺寸
        if logits.shape[2:] != original_size:
            logits = F.interpolate(logits, size=original_size, mode='bilinear', align_corners=False)
        
        return logits


