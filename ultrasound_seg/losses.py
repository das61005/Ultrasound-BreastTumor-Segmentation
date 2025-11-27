from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from .config import LossConfig


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int, smooth: float = 1e-6):
    probs = torch.softmax(logits, dim=1)
    targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
    intersect = (probs * targets_one_hot).sum(dim=(0, 2, 3))
    cardinality = probs.pow(2).sum(dim=(0, 2, 3)) + targets_one_hot.pow(2).sum(dim=(0, 2, 3))
    dice = (2 * intersect + smooth) / (cardinality + smooth)
    return 1 - dice.mean()


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0):
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()
    targets_one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    weight = (1 - probs) ** gamma
    focal = -(weight * targets_one_hot * log_probs).sum(dim=1)
    return focal.mean()


class LossManager:
    def __init__(self, cfg: LossConfig, num_classes: int, class_weights: Optional[torch.Tensor] = None, device: str = "cuda"):
        self.cfg = cfg
        self.num_classes = num_classes
        self.device = device
        
        # 如果有類別權重，使用加權 CrossEntropyLoss
        if class_weights is not None:
            if isinstance(class_weights, (list, tuple)):
                class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
            self.ce_loss = torch.nn.CrossEntropyLoss(
                weight=class_weights,
                label_smoothing=cfg.label_smoothing
            )
        else:
            self.ce_loss = torch.nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    def __call__(self, logits, targets, aux_logits: Optional[torch.Tensor] = None):
        total_loss = 0.0
        if self.cfg.ce_weight > 0:
            total_loss += self.cfg.ce_weight * self.ce_loss(logits, targets)
        if self.cfg.dice_weight > 0:
            total_loss += self.cfg.dice_weight * dice_loss(logits, targets, self.num_classes)
        if self.cfg.focal_weight > 0:
            total_loss += self.cfg.focal_weight * focal_loss(logits, targets, self.cfg.focal_gamma)

        # PSPNet auxiliary head: 使用主 CE loss 的一半權重
        if aux_logits is not None:
            aux_weight = 0.5 * self.cfg.ce_weight if self.cfg.ce_weight > 0 else 0.2
            total_loss += aux_weight * self.ce_loss(aux_logits, targets)
        return total_loss


