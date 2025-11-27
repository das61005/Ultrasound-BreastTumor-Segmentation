from __future__ import annotations

import argparse

from ultrasound_seg import TrainingConfig, load_config
from ultrasound_seg.trainer_singleclass import SingleClassSegmentationTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Ultrasound Single-Class Selective Segmentation Trainer")
    parser.add_argument("--config", type=str, default=None, help="YAML 配置檔路徑")
    parser.add_argument("--target", type=str, required=True, choices=["benign", "malignant"], 
                       help="要訓練的腫瘤類型: benign (良性) 或 malignant (惡性)")
    parser.add_argument("--model", type=str, help="模型名稱: unet / pspnet / sam")
    parser.add_argument("--epochs", type=int, help="訓練輪數")
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--lr", type=float, help="學習率")
    return parser.parse_args()


def override_from_args(cfg: TrainingConfig, args) -> TrainingConfig:
    if args.model:
        cfg.model.name = args.model
    if args.epochs:
        cfg.optim.epochs = args.epochs
        cfg.optim.cosine_t_max = args.epochs
    if args.batch_size:
        cfg.optim.batch_size = args.batch_size
    if args.lr:
        cfg.optim.learning_rate = args.lr
    return cfg


def main():
    args = parse_args()
    cfg = load_config(args.config) if args.config else TrainingConfig()
    cfg = override_from_args(cfg, args)
    
    # 確保 num_classes 設置為 2（背景和目標腫瘤）
    if cfg.dataset.num_classes != 2:
        print(f"⚠️  警告: num_classes 設置為 {cfg.dataset.num_classes}，單類別分割需要 2 個類別")
        print("   自動設置為 2（背景=0, 目標腫瘤=1）")
        cfg.dataset.num_classes = 2
    
    # 清空 class_map
    cfg.dataset.class_map = None
    
    target_type_name = "良性" if args.target == "benign" else "惡性"
    other_type_name = "惡性" if args.target == "benign" else "良性"
    
    print("\n" + "="*70)
    print("單類別選擇性分割訓練")
    print("="*70)
    print(f"目標腫瘤類型: {args.target} ({target_type_name})")
    print(f"另一種腫瘤類型: {other_type_name} (將被轉換為背景)")
    print(f"類別配置: 背景=0, {target_type_name}=1")
    print(f"訓練目錄: {cfg.dataset.train_dir}")
    print(f"驗證目錄: {cfg.dataset.val_dir}")
    print(f"類別數量: {cfg.dataset.num_classes}")
    print("="*70 + "\n")
    
    trainer = SingleClassSegmentationTrainer(cfg, target_tumor_type=args.target)
    trainer.train()


if __name__ == "__main__":
    main()


