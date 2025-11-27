from __future__ import annotations

import argparse

from ultrasound_seg import TrainingConfig, load_config
from ultrasound_seg.trainer import SegmentationTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Ultrasound Segmentation Trainer")
    parser.add_argument("--config", type=str, default=None, help="YAML 配置檔路徑")
    parser.add_argument("--model", type=str, help="模型名稱: unet / pspnet / sam")
    parser.add_argument("--tumor_type", type=str, help="資料夾腫瘤型別")
    parser.add_argument("--epochs", type=int, help="訓練輪數")
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--lr", type=float, help="學習率")
    return parser.parse_args()


def override_from_args(cfg: TrainingConfig, args) -> TrainingConfig:
    if args.model:
        cfg.model.name = args.model
    if args.tumor_type:
        cfg.dataset.tumor_type = args.tumor_type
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
    trainer = SegmentationTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()


