from __future__ import annotations

import argparse

from ultrasound_seg import TrainingConfig, load_config
from ultrasound_seg.trainer_multiclass import MultiClassSegmentationTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Ultrasound Multi-Class Segmentation Trainer")
    parser.add_argument("--config", type=str, default=None, help="YAML 配置檔路徑")
    parser.add_argument("--model", type=str, help="模型名稱: unet / pspnet / sam")
    parser.add_argument("--epochs", type=int, help="訓練輪數")
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--lr", type=float, help="學習率")
    parser.add_argument("--resume", type=str, default=None, 
                       help="從 checkpoint 恢復訓練（提供 checkpoint 路徑，或使用 'latest' 自動找到最新的）")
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
    
    # 確保 num_classes 設置為 3（背景、良性、惡性）
    if cfg.dataset.num_classes != 3:
        print(f"⚠️  警告: num_classes 設置為 {cfg.dataset.num_classes}，多類別分割需要 3 個類別")
        print("   自動設置為 3（背景=0, 良性=1, 惡性=2）")
        cfg.dataset.num_classes = 3
    
    # 清空 class_map，因為多類別數據集會自動根據目錄分配類別
    cfg.dataset.class_map = None
    
    print("\n" + "="*70)
    print("多類別分割訓練")
    print("="*70)
    print(f"類別配置: 背景=0, 良性=1, 惡性=2")
    print(f"訓練目錄: {cfg.dataset.train_dir}")
    print(f"驗證目錄: {cfg.dataset.val_dir}")
    print(f"類別數量: {cfg.dataset.num_classes}")
    print("="*70 + "\n")
    
    trainer = MultiClassSegmentationTrainer(cfg)
    
    # 處理 resume 參數
    resume_from = None
    if args.resume:
        if args.resume.lower() == "latest":
            # 自動找到最新的 checkpoint
            from pathlib import Path
            ckpt_dir = Path(cfg.logging.checkpoint_dir) / cfg.logging.experiment_name
            latest_ckpt = ckpt_dir / "latest.pth"
            best_ckpt = ckpt_dir / "best.pth"
            
            if latest_ckpt.exists():
                resume_from = str(latest_ckpt)
                print(f"📂 自動找到最新 checkpoint: {resume_from}")
            elif best_ckpt.exists():
                # 如果沒有 latest.pth，使用 best.pth（只有模型權重，沒有訓練狀態）
                resume_from = str(best_ckpt)
                print(f"📂 找到 best checkpoint: {resume_from}")
                print("   ⚠️  注意：此 checkpoint 只包含模型權重，訓練狀態將從頭開始")
            else:
                print(f"⚠️  找不到任何 checkpoint")
                print("   將從頭開始訓練")
        else:
            resume_from = args.resume
            print(f"📂 使用指定的 checkpoint: {resume_from}")
    
    trainer.train(resume_from=resume_from)


if __name__ == "__main__":
    main()

