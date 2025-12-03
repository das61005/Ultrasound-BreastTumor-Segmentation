from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


@dataclass
class DatasetConfig:
    train_dir: str = "./data/train"
    val_dir: str = "./data/validation"
    tumor_type: str = "mixed"
    image_suffix: str = "_images"
    mask_suffix: str = "_masks"
    num_classes: int = 3
    class_map: Optional[Dict[int, int]] = None
    mask_format: str = "grayscale"

    def image_dir(self, split: str) -> Path:
        base = self.train_dir if split == "train" else self.val_dir
        return Path(base) / f"{self.tumor_type}{self.image_suffix}"

    def mask_dir(self, split: str) -> Path:
        base = self.train_dir if split == "train" else self.val_dir
        return Path(base) / f"{self.tumor_type}{self.mask_suffix}"


@dataclass
class AugmentationConfig:
    input_size: Tuple[int, int] = (512, 512)
    normalize: bool = False
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    horizontal_flip_p: float = 0.5
    vertical_flip_p: float = 0.0
    rotation_limit: int = 15
    color_jitter: float = 0.0
    extra_rotations: int = 0
    use_simple_augmentation: bool = False  # 使用简化增强：原始+左右翻转+7.5度+15度+(-7.5度)，总共5倍数据


@dataclass
class OptimConfig:
    epochs: int = 200
    batch_size: int = 8
    val_batch_size: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    cosine_t_max: int = 200
    warmup_epochs: int = 0


@dataclass
class ModelConfig:
    name: str = "unet"
    encoder: str = "resnet50"
    pretrained: bool = True
    pretrained_weights: Optional[str] = "imagenet"
    decoder_channels: Tuple[int, int, int, int, int] = (256, 128, 64, 32, 16)
    sam_checkpoint: Optional[str] = None
    sam_model_type: str = "vit_b"
    sam_freeze_image_encoder: bool = True


@dataclass
class LoggingConfig:
    log_dir: str = "./logs"
    checkpoint_dir: str = "./checkpoints"
    experiment_name: str = "ultrasound_seg"
    early_stopping_patience: int = 15
    early_stopping_delta: float = 1e-4
    num_workers: int = 0


@dataclass
class LossConfig:
    dice_weight: float = 1.0
    ce_weight: float = 1.0
    focal_weight: float = 0.0
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0


@dataclass
class TrainingConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    augmentations: AugmentationConfig = field(default_factory=AugmentationConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    device: str = "cuda"
    mixed_precision: bool = True
    seed: int = 42

    @property
    def run_dir(self) -> Path:
        return Path(self.logging.log_dir) / self.logging.experiment_name


def _dict_to_dataclass(data: Dict) -> TrainingConfig:
    return TrainingConfig(
        dataset=DatasetConfig(**data.get("dataset", {})),
        augmentations=AugmentationConfig(**data.get("augmentations", {})),
        optim=OptimConfig(**data.get("optim", {})),
        model=ModelConfig(**data.get("model", {})),
        logging=LoggingConfig(**data.get("logging", {})),
        loss=LossConfig(**data.get("loss", {})),
        device=data.get("device", "cuda"),
        mixed_precision=data.get("mixed_precision", True),
        seed=data.get("seed", 42),
    )


def load_config(path: Optional[Union[str, Path]]) -> TrainingConfig:
    if path is None:
        return TrainingConfig()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix in {".yml", ".yaml"}:
        if yaml is None:
            raise ImportError("PyYAML 未安裝，無法讀取 YAML 配置")
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    else:
        raise ValueError(f"不支援的配置副檔名: {path.suffix}")

    return _dict_to_dataclass(data or {})


