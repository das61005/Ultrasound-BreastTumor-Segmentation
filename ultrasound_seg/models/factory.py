from __future__ import annotations

from torch import nn

from ..config import ModelConfig
from .pspnet import ResNetPSPNet
from .sam import SAMAdapter
from .unet import ResNetUNet


def build_model(cfg: ModelConfig, num_classes: int) -> nn.Module:
    name = cfg.name.lower()
    if name == "unet":
        return ResNetUNet(
            num_classes=num_classes,
            encoder_name=cfg.encoder,
            pretrained=cfg.pretrained,
            decoder_channels=cfg.decoder_channels,
        )
    if name == "pspnet":
        return ResNetPSPNet(
            num_classes=num_classes,
            encoder_name=cfg.encoder,
            pretrained=cfg.pretrained,
        )
    if name == "sam":
        if cfg.sam_checkpoint is None:
            raise ValueError("使用 SAM 需提供 sam_checkpoint 路徑")
        return SAMAdapter(
            num_classes=num_classes,
            checkpoint=cfg.sam_checkpoint,
            model_type=cfg.sam_model_type,
            freeze_image_encoder=cfg.sam_freeze_image_encoder,
        )
    raise ValueError(f"未知模型 {cfg.name}")


