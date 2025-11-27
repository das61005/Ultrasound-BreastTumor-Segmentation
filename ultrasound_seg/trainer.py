from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path
from pprint import pprint
from typing import Dict, Optional, Tuple

import torch
from torch.cuda import amp
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .config import TrainingConfig
from .data import MultiAugmentedDataset, UltrasoundSegDataset
from .data.transforms import build_extra_transforms, build_transforms
from .losses import LossManager
from .metrics import compute_iou
from .models import build_model
from .utils import ensure_dir, seed_everything


class EarlyStopping:
    def __init__(self, patience: int = 15, delta: float = 1e-4):
        self.patience = patience
        self.delta = delta
        self.best_score: Optional[float] = None
        self.counter = 0
        self.should_stop = False

    def update(self, value: float) -> None:
        if self.best_score is None or value > self.best_score + self.delta:
            self.best_score = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


class SegmentationTrainer:
    def __init__(self, cfg: TrainingConfig) -> None:
        self.cfg = cfg
        seed_everything(cfg.seed)
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.scaler = amp.GradScaler(enabled=cfg.mixed_precision)

        self.train_loader, self.val_loader = self._build_dataloaders()
        self.model = build_model(cfg.model, cfg.dataset.num_classes).to(self.device)
        
        # 計算類別權重用於處理類別不平衡
        class_weights = self._compute_class_weights()
        self.loss_fn = LossManager(cfg.loss, cfg.dataset.num_classes, class_weights, str(self.device))
        lr = float(cfg.optim.learning_rate)
        weight_decay = float(cfg.optim.weight_decay)
        self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = None
        if cfg.optim.scheduler == "cosine":
            t_max = int(cfg.optim.cosine_t_max)
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=t_max)

        self.early_stopping = EarlyStopping(
            patience=cfg.logging.early_stopping_patience,
            delta=cfg.logging.early_stopping_delta,
        )

        run_dir = ensure_dir(cfg.run_dir)
        ckpt_dir = ensure_dir(Path(cfg.logging.checkpoint_dir) / cfg.logging.experiment_name)
        self.checkpoint_path = ckpt_dir / "best.pth"
        self.latest_checkpoint_path = ckpt_dir / "latest.pth"
        self.writer = SummaryWriter(log_dir=run_dir)
        self.best_metric = 0.0
        self.start_epoch = 1
        self.history = []
        self.history_path = run_dir / "training_history.csv"
        self.plots_dir = ensure_dir(run_dir / "plots")

    def _compute_class_weights(self) -> Optional[torch.Tensor]:
        """計算類別權重以處理類別不平衡（默認返回 None，子類可以覆寫）"""
        return None
    
    def _build_dataloaders(self):
        train_tf = build_transforms(self.cfg.augmentations, is_train=True)
        val_tf = build_transforms(self.cfg.augmentations, is_train=False)
        datasets_kwargs: Dict = {
            "class_map": self.cfg.dataset.class_map,
            "grayscale_masks": self.cfg.dataset.mask_format == "grayscale",
        }
        train_dataset = UltrasoundSegDataset(
            self.cfg.dataset.image_dir("train"),
            self.cfg.dataset.mask_dir("train"),
            transforms=train_tf,
            **datasets_kwargs,
        )
        extras = build_extra_transforms(self.cfg.augmentations)
        if extras:
            train_dataset = MultiAugmentedDataset(train_dataset, extras)

        val_dataset = UltrasoundSegDataset(
            self.cfg.dataset.image_dir("val"),
            self.cfg.dataset.mask_dir("val"),
            transforms=val_tf,
            **datasets_kwargs,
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

    def load_checkpoint(self, checkpoint_path: str, resume: bool = True) -> int:
        """
        從 checkpoint 加載模型和訓練狀態
        
        Args:
            checkpoint_path: checkpoint 文件路徑
            resume: 是否恢復訓練狀態（optimizer, scheduler, epoch 等）
        
        Returns:
            恢復的 epoch 數量，如果 resume=False 則返回 0
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint 不存在: {checkpoint_path}")
        
        print(f"📂 正在加載 checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加載模型權重
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            # 完整 checkpoint（包含訓練狀態）
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print("✅ 模型權重已加載")
            
            if resume:
                # 恢復訓練狀態
                if 'optimizer_state_dict' in checkpoint:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    print("✅ Optimizer 狀態已恢復")
                
                if 'scheduler_state_dict' in checkpoint and self.scheduler:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    print("✅ Scheduler 狀態已恢復")
                
                if 'scaler_state_dict' in checkpoint:
                    self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
                    print("✅ GradScaler 狀態已恢復")
                
                if 'epoch' in checkpoint:
                    self.start_epoch = checkpoint['epoch'] + 1
                    print(f"✅ 將從 Epoch {self.start_epoch} 繼續訓練")
                
                if 'best_metric' in checkpoint:
                    self.best_metric = checkpoint['best_metric']
                    print(f"✅ 最佳指標已恢復: {self.best_metric:.4f}")
                
                if 'early_stopping_state' in checkpoint and hasattr(self.early_stopping, 'counter'):
                    self.early_stopping.counter = checkpoint['early_stopping_state'].get('counter', 0)
                    self.early_stopping.best_score = checkpoint['early_stopping_state'].get('best_score', 0.0)
                    print(f"✅ Early stopping 狀態已恢復")
                
                return self.start_epoch - 1
            else:
                print("✅ 只加載模型權重，不恢復訓練狀態")
                return 0
        else:
            # 只有模型權重（舊格式）
            self.model.load_state_dict(checkpoint)
            print("✅ 模型權重已加載（舊格式，僅權重）")
            if resume:
                print("⚠️  此 checkpoint 不包含訓練狀態，將從頭開始訓練")
            return 0
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存完整的訓練 checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
            'early_stopping_state': {
                'counter': self.early_stopping.counter,
                'best_score': self.early_stopping.best_score,
            },
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if hasattr(self.scaler, 'state_dict'):
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        # 保存最新 checkpoint
        torch.save(checkpoint, self.latest_checkpoint_path)
        
        # 如果是最佳模型，也保存最佳 checkpoint（僅權重，兼容舊格式）
        if is_best:
            torch.save(self.model.state_dict(), self.checkpoint_path)

    def train(self, resume_from: Optional[str] = None) -> None:
        """
        開始訓練
        
        Args:
            resume_from: 可選的 checkpoint 路徑，如果提供則從該 checkpoint 恢復訓練
        """
        epochs = self.cfg.optim.epochs
        
        # 如果指定了 resume checkpoint，則加載
        if resume_from:
            self.load_checkpoint(resume_from, resume=True)
        elif self.latest_checkpoint_path.exists():
            # 如果存在 latest checkpoint，詢問是否恢復
            print(f"📂 發現已有訓練記錄: {self.latest_checkpoint_path}")
            print("   如需從最新 checkpoint 恢復，請使用 --resume 參數")
        
        self._log_run_configuration()
        for epoch in range(self.start_epoch, epochs + 1):
            train_loss, train_metrics = self._train_one_epoch(epoch, epochs)
            val_loss, val_metrics = self._validate(epoch)
            val_metric = val_metrics.get("iou", 0.0)
            if self.scheduler:
                self.scheduler.step()

            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("Loss/val", val_loss, epoch)
            self.writer.add_scalar("IoU/train", train_metrics.get("iou", 0.0), epoch)
            self.writer.add_scalar("IoU/validation", val_metric, epoch)
            self.writer.add_scalar("Dice/train", train_metrics.get("dice", 0.0), epoch)
            self.writer.add_scalar("Dice/validation", val_metrics.get("dice", 0.0), epoch)
            self.writer.add_scalar("Precision/train", train_metrics.get("precision", 0.0), epoch)
            self.writer.add_scalar("Precision/validation", val_metrics.get("precision", 0.0), epoch)
            self.writer.add_scalar("Recall/train", train_metrics.get("recall", 0.0), epoch)
            self.writer.add_scalar("Recall/validation", val_metrics.get("recall", 0.0), epoch)
            self.writer.add_scalar("LR", self.optimizer.param_groups[0]["lr"], epoch)

            is_best = False
            if val_metric > self.best_metric:
                self.best_metric = val_metric
                is_best = True
            
            # 保存最新的 checkpoint（包含完整訓練狀態）
            self._save_checkpoint(epoch, is_best=is_best)

            self.early_stopping.update(val_metric)
            if self.early_stopping.should_stop:
                print("🛑 Early stopping triggered.")
                break

            self._log_epoch_summary(
                epoch,
                epochs,
                train_loss,
                val_loss,
                train_metrics,
                val_metrics,
                self.optimizer.param_groups[0]["lr"],
            )
            self._store_history(
                epoch,
                train_loss,
                val_loss,
                train_metrics,
                val_metrics,
                self.optimizer.param_groups[0]["lr"],
            )

        self.writer.close()
        self._save_history()

    def _train_one_epoch(self, epoch: int, total_epochs: int) -> Tuple[float, Dict[str, float]]:
        self.model.train()
        running_loss = 0.0
        metrics_totals = self._init_metrics_totals()
        loop = tqdm(self.train_loader, desc=f"Epoch {epoch}/{total_epochs} - Train")
        for batch in loop:
            images = batch["image"].to(self.device, dtype=torch.float32, non_blocking=True)
            masks = batch["mask"].to(self.device, dtype=torch.long, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)

            with amp.autocast(enabled=self.cfg.mixed_precision):
                outputs = self.model(images)
                if isinstance(outputs, tuple):
                    logits, aux = outputs
                else:
                    logits, aux = outputs, None
                loss = self.loss_fn(logits, masks, aux)
                batch_metrics = self._compute_metrics(logits, masks)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()
            self._accumulate_metrics(metrics_totals, batch_metrics)
            loop.set_postfix(loss=loss.item())

        avg_metrics = self._average_metrics(metrics_totals, len(self.train_loader))
        return running_loss / len(self.train_loader), avg_metrics

    def _validate(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        self.model.eval()
        loss_total = 0.0
        metrics_totals = self._init_metrics_totals()
        loop = tqdm(self.val_loader, desc=f"Epoch {epoch} - Val")
        with torch.no_grad():
            for batch in loop:
                images = batch["image"].to(self.device, dtype=torch.float32, non_blocking=True)
                masks = batch["mask"].to(self.device, dtype=torch.long, non_blocking=True)
                outputs = self.model(images)
                if isinstance(outputs, tuple):
                    logits, aux = outputs
                else:
                    logits, aux = outputs, None
                loss = self.loss_fn(logits, masks, aux)
                batch_metrics = self._compute_metrics(logits, masks)
                loss_total += loss.item()
                self._accumulate_metrics(metrics_totals, batch_metrics)
                loop.set_postfix(iou=batch_metrics["iou"])

        avg_metrics = self._average_metrics(metrics_totals, len(self.val_loader))
        return loss_total / len(self.val_loader), avg_metrics

    def _compute_metrics(self, logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        with torch.no_grad():
            num_classes = self.cfg.dataset.num_classes
            preds = logits.argmax(dim=1)
            iou = compute_iou(logits, targets, num_classes).item()
            dice_scores = []
            precisions = []
            recalls = []
            preds_flat = preds.view(-1)
            targets_flat = targets.view(-1)
            for cls in range(num_classes):
                pred_mask = preds_flat == cls
                target_mask = targets_flat == cls
                tp = torch.logical_and(pred_mask, target_mask).sum().item()
                fp = torch.logical_and(pred_mask, torch.logical_not(target_mask)).sum().item()
                fn = torch.logical_and(torch.logical_not(pred_mask), target_mask).sum().item()
                denom = 2 * tp + fp + fn
                if denom > 0:
                    dice_scores.append((2 * tp + 1e-6) / (denom + 1e-6))
                if tp + fp > 0:
                    precisions.append((tp + 1e-6) / (tp + fp + 1e-6))
                if tp + fn > 0:
                    recalls.append((tp + 1e-6) / (tp + fn + 1e-6))

            dice = sum(dice_scores) / len(dice_scores) if dice_scores else 0.0
            precision = sum(precisions) / len(precisions) if precisions else 0.0
            recall = sum(recalls) / len(recalls) if recalls else 0.0
            return {"iou": iou, "dice": dice, "precision": precision, "recall": recall}

    @staticmethod
    def _init_metrics_totals() -> Dict[str, float]:
        return {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}

    @staticmethod
    def _accumulate_metrics(totals: Dict[str, float], batch_metrics: Dict[str, float]) -> None:
        for key in totals:
            totals[key] += batch_metrics.get(key, 0.0)

    @staticmethod
    def _average_metrics(totals: Dict[str, float], count: int) -> Dict[str, float]:
        divisor = max(count, 1)
        return {key: totals[key] / divisor for key in totals}

    def _log_run_configuration(self) -> None:
        print("\n===== Training Configuration =====")
        pprint(asdict(self.cfg))
        print("\n===== Model Summary =====")
        print(self.model)
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"總參數量: {total_params:,} (可訓練: {trainable_params:,})")

    def _log_epoch_summary(
        self,
        epoch: int,
        total_epochs: int,
        train_loss: float,
        val_loss: float,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        learning_rate: float,
    ) -> None:
        train_iou = train_metrics.get('iou', 0.0)
        val_iou = val_metrics.get('iou', 0.0)
        
        # 使用對齊格式讓輸出更整齊
        print(f"\n{'='*70}")
        print(f"Epoch {epoch:3d}/{total_epochs} Summary")
        print(f"{'='*70}")
        print(f"{'Learning Rate':<20} {learning_rate:.6f}")
        print(f"{'Train Loss':<20} {train_loss:.4f}")
        print(f"{'Val Loss':<20} {val_loss:.4f}")
        print(f"{'Train IoU':<20} {train_iou:.4f}")
        print(f"{'Val IoU':<20} {val_iou:.4f}")
        print(f"{'='*70}\n")

    def _store_history(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        learning_rate: float,
    ) -> None:
        self.history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_iou": train_metrics.get("iou", 0.0),
                "val_iou": val_metrics.get("iou", 0.0),
                "train_dice": train_metrics.get("dice", 0.0),
                "val_dice": val_metrics.get("dice", 0.0),
                "train_precision": train_metrics.get("precision", 0.0),
                "val_precision": val_metrics.get("precision", 0.0),
                "train_recall": train_metrics.get("recall", 0.0),
                "val_recall": val_metrics.get("recall", 0.0),
                "learning_rate": learning_rate,
            }
        )

    def _save_history(self) -> None:
        if not self.history:
            return
        fieldnames = [
            "epoch",
            "train_loss",
            "val_loss",
            "train_iou",
            "val_iou",
            "train_dice",
            "val_dice",
            "train_precision",
            "val_precision",
            "train_recall",
            "val_recall",
            "learning_rate",
        ]
        with self.history_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.history:
                writer.writerow(row)
        print(f"📄 訓練歷程已儲存至 {self.history_path}")
        self._save_plots()

    def _save_plots(self) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("⚠️ 未安裝 matplotlib，略過圖表輸出。")
            return

        epochs = [row["epoch"] for row in self.history]

        def save_plot(keys, title, ylabel, filename):
            plt.figure(figsize=(8, 5))
            for key in keys:
                values = [row[key] for row in self.history]
                plt.plot(epochs, values, label=key.replace("_", " ").title())
            plt.title(title)
            plt.xlabel("Epoch")
            plt.ylabel(ylabel)
            plt.grid(True, linestyle="--", alpha=0.4)
            plt.legend()
            plt.tight_layout()
            output_path = self.plots_dir / filename
            plt.savefig(output_path, dpi=200)
            plt.close()
            print(f"🖼️ 圖表已輸出：{output_path}")

        save_plot(["train_loss", "val_loss"], "Loss Curve", "Loss", "loss_curve.png")
        save_plot(["train_iou", "val_iou"], "IoU Curve", "IoU", "iou_curve.png")
        save_plot(["train_dice", "val_dice"], "Dice Curve", "Dice", "dice_curve.png")
        save_plot(
            ["train_precision", "val_precision", "train_recall", "val_recall"],
            "Precision & Recall",
            "Score",
            "precision_recall.png",
        )
        save_plot(["learning_rate"], "Learning Rate Schedule", "LR", "lr_curve.png")


