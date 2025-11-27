"""
Ultrasound tumor segmentation toolkit.

Provides modular building blocks for training UNet, PSPNet, and SAM-based
models on breast ultrasound datasets with PyTorch.
"""

from .config import TrainingConfig, load_config  # noqa: F401
from .trainer import SegmentationTrainer  # noqa: F401
from .trainer_multiclass import MultiClassSegmentationTrainer  # noqa: F401
from .trainer_singleclass import SingleClassSegmentationTrainer  # noqa: F401


