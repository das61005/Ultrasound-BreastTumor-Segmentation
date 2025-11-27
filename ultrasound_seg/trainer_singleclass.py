from __future__ import annotations

import torch
from typing import Dict, Optional

from .trainer import SegmentationTrainer
from .data import (
    SingleClassUltrasoundSegDataset,
    MultiAugmentedSingleClassDataset,
    build_extra_transforms,
    build_transforms,
)


class SingleClassSegmentationTrainer(SegmentationTrainer):
    """
    單類別分割訓練器
    
    只訓練一種腫瘤類型（benign 或 malignant），將另一種類型轉換為背景。
    這樣可以進行二分類訓練（背景 vs 目標腫瘤）。
    """

    def __init__(self, cfg, target_tumor_type: str = "malignant"):
        """
        Args:
            cfg: 訓練配置
            target_tumor_type: 要訓練的腫瘤類型 "benign" 或 "malignant"
        """
        self.target_tumor_type = target_tumor_type
        # 自動更新實驗名稱，包含目標類型
        if hasattr(cfg.logging, 'experiment_name'):
            original_name = cfg.logging.experiment_name
            if target_tumor_type not in original_name:
                cfg.logging.experiment_name = f"{original_name}_{target_tumor_type}"
        super().__init__(cfg)

    def _compute_class_weights(self):
        """計算類別權重以處理類別不平衡問題（背景 vs 目標腫瘤）"""
        import numpy as np
        from collections import Counter
        
        # 從訓練數據集中計算類別分佈
        dataset = self.train_loader.dataset
        # 如果是包裝的數據集，獲取底層數據集
        base_dataset = dataset
        while hasattr(base_dataset, 'dataset'):
            base_dataset = base_dataset.dataset
        
        if not hasattr(base_dataset, 'image_paths'):
            print("⚠️  無法計算類別權重，使用默認權重")
            return None
        
        # 採樣計算類別分佈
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
        
        num_classes = self.cfg.dataset.num_classes  # 應該是 2
        weights = []
        
        for cls in range(num_classes):
            count = class_counts.get(cls, 1)
            # 使用逆頻率加權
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
        """構建單類別數據加載器"""
        from torch.utils.data import DataLoader

        train_tf = build_transforms(self.cfg.augmentations, is_train=True)
        val_tf = build_transforms(self.cfg.augmentations, is_train=False)

        # 從 train_dir 獲取基礎目錄（例如 "./data/train" -> "./data"）
        from pathlib import Path
        train_dir_path = Path(self.cfg.dataset.train_dir)
        base_dir = str(train_dir_path.parent)  # "./data/train" -> "./data"
        
        # 使用單類別數據集
        train_dataset = SingleClassUltrasoundSegDataset(
            base_dir=base_dir,
            split="train",
            target_tumor_type=self.target_tumor_type,
            transforms=train_tf,
            grayscale_masks=self.cfg.dataset.mask_format == "grayscale",
            num_classes=self.cfg.dataset.num_classes,
        )

        extras = build_extra_transforms(self.cfg.augmentations)
        if extras:
            train_dataset = MultiAugmentedSingleClassDataset(train_dataset, extras)

        val_dataset = SingleClassUltrasoundSegDataset(
            base_dir=base_dir,
            split="validation",
            target_tumor_type=self.target_tumor_type,
            transforms=val_tf,
            grayscale_masks=self.cfg.dataset.mask_format == "grayscale",
            num_classes=self.cfg.dataset.num_classes,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.cfg.optim.batch_size,
            shuffle=True,
            num_workers=self.cfg.logging.num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.cfg.optim.val_batch_size,
            shuffle=False,
            num_workers=self.cfg.logging.num_workers,
            pin_memory=True,
        )
        return train_loader, val_loader

