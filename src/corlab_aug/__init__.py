"""corlab_aug — region-aware data augmentation for medical image segmentation.

The package separates two operations that the original prototype notebooks
conflated, and whose conflation caused the failures documented in
docs/FAILURE_ANALYSIS.md:

- Spatial (geometric) transforms are applied jointly to image and mask, never
  restricted to a region  (see ``transforms.paired_spatial``).
- Intensity transforms may be restricted to a region, and that region is derived
  independently of the ground-truth mask (see ``region_augmentation``).
"""

from .config import ConfigError, ExperimentConfig, load_config
from .metrics import binary_confusion, dice_score
from .region_augmentation import (
    RegionMode,
    build_region,
    region_intensity_augment,
)
from .reproducibility import ReproInfo, reproducibility_info, seed_everything
from .schedules import fixed_schedule, oscillating_schedule, progressive_schedule
from .transforms import SpatialParams, paired_spatial, sample_spatial_params

__all__ = [
    "SpatialParams",
    "paired_spatial",
    "sample_spatial_params",
    "RegionMode",
    "build_region",
    "region_intensity_augment",
    "fixed_schedule",
    "oscillating_schedule",
    "progressive_schedule",
    "seed_everything",
    "ReproInfo",
    "reproducibility_info",
    "dice_score",
    "binary_confusion",
    "ExperimentConfig",
    "load_config",
    "ConfigError",
]

__version__ = "0.1.0"
