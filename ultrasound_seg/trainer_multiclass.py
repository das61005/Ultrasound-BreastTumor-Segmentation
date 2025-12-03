from __future__ import annotations

import torch
from typing import Dict, Optional

from .trainer import SegmentationTrainer
from .data import (
    MultiClassUltrasoundSegDataset,
    MultiAugmentedMultiClassDataset,
    build_extra_transforms,
    build_transforms,
)
from .data.transforms import build_simple_extra_transforms


class MultiClassSegmentationTrainer(SegmentationTrainer):
    """
    多類別分割訓練器
    
    使用 MultiClassUltrasoundSegDataset，根據數據來源目錄自動區分類別：
    - benign -> 類別 1
    - malignant -> 類別 2
    - 背景 (mask=0) -> 類別 0
    """

    def _compute_class_weights(self):
        """計算類別權重以處理多類別不平衡問題"""
        import numpy as np
        from collections import Counter
        
        # 從訓練數據集中計算類別分佈
        dataset = self.train_loader.dataset
        # 如果是包裝的數據集（如 MultiAugmentedMultiClassDataset），獲取底層數據集
        base_dataset = dataset
        while hasattr(base_dataset, 'dataset'):
            base_dataset = base_dataset.dataset
        
        if not hasattr(base_dataset, 'image_paths'):
            print("⚠️  無法計算類別權重，使用默認權重")
            return None
        
        # 採樣計算類別分佈（為了效率，只計算部分樣本）
        num_samples = min(500, len(dataset))
        class_counts = Counter()
        total_pixels = 0
        
        print(f"📊 正在計算類別權重（採樣 {num_samples} 個樣本）...")
        indices = np.linspace(0, len(dataset) - 1, num_samples, dtype=int)
        
        for idx in indices:
            try:
                sample = dataset[idx]
                mask = sample['mask']
                # 處理 torch.Tensor 或 numpy.ndarray
                if hasattr(mask, 'numpy'):
                    mask = mask.numpy()
                elif torch.is_tensor(mask):
                    mask = mask.cpu().numpy()
                
                unique, counts = np.unique(mask, return_counts=True)
                for cls, cnt in zip(unique, counts):
                    class_counts[int(cls)] += cnt
                    total_pixels += cnt
            except Exception as e:
                continue
        
        num_classes = self.cfg.dataset.num_classes
        weights = []
        
        for cls in range(num_classes):
            count = class_counts.get(cls, 1)
            # 使用逆頻率加權：總像素數 / (類別數 * 類別像素數)
            weight = total_pixels / (num_classes * count) if count > 0 else 1.0
            weights.append(weight)
        
        # 正規化權重（讓最小權重為 1.0）
        weights = np.array(weights)
        if weights.min() > 0:
            weights = weights / weights.min()
        
        weight_dict = {i: float(w) for i, w in enumerate(weights)}
        print(f"📊 類別權重: {weight_dict}")
        return torch.tensor(weights, dtype=torch.float32, device=str(self.device))

    def _build_dataloaders(self):
        """構建多類別數據加載器"""
        from torch.utils.data import DataLoader

        train_tf = build_transforms(self.cfg.augmentations, is_train=True)
        val_tf = build_transforms(self.cfg.augmentations, is_train=False)

        # 從 train_dir 獲取基礎目錄（例如 "./data/train" -> "./data"）
        from pathlib import Path
        train_dir_path = Path(self.cfg.dataset.train_dir)
        base_dir = str(train_dir_path.parent)  # "./data/train" -> "./data"
        
        # 使用多類別數據集
        train_dataset = MultiClassUltrasoundSegDataset(
            base_dir=base_dir,
            split="train",
            tumor_types=["benign", "malignant"],
            transforms=train_tf,
            grayscale_masks=self.cfg.dataset.mask_format == "grayscale",
            num_classes=self.cfg.dataset.num_classes,
        )

        # 根据配置选择使用简化增强还是原始增强
        if self.cfg.augmentations.use_simple_augmentation:
            extras = build_simple_extra_transforms(self.cfg.augmentations)
            if extras:
                train_dataset = MultiAugmentedMultiClassDataset(train_dataset, extras)
        else:
            extras = build_extra_transforms(self.cfg.augmentations)
            if extras:
                train_dataset = MultiAugmentedMultiClassDataset(train_dataset, extras)

        val_dataset = MultiClassUltrasoundSegDataset(
            base_dir=base_dir,
            split="validation",
            tumor_types=["benign", "malignant"],
            transforms=val_tf,
            grayscale_masks=self.cfg.dataset.mask_format == "grayscale",
            num_classes=self.cfg.dataset.num_classes,
        )

        # Windows 上如果 num_workers > 0，pin_memory 可能會導致問題
        import platform
        pin_memory = True
        if platform.system() == "Windows" and self.cfg.logging.num_workers > 0:
            pin_memory = False
            print("⚠️  Windows 系統檢測：num_workers > 0，已自動設置 pin_memory=False")

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.cfg.optim.batch_size,
            shuffle=True,
            num_workers=self.cfg.logging.num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.cfg.optim.val_batch_size,
            shuffle=False,
            num_workers=self.cfg.logging.num_workers,
            pin_memory=pin_memory,
        )
        return train_loader, val_loader

