"""Experiment configuration: typed dataclasses loaded from YAML, validated early.

Dataclasses (not Pydantic) keep the dependency footprint small and the smoke path
fast; validation is explicit in :meth:`ExperimentConfig.validate`, which fails with a
clear message rather than surfacing a confusing error deep in training.

The config encodes one experiment condition. The four ablation arms are four YAML
files that differ only in ``region_mode`` and which augmentation blocks are enabled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .region_augmentation import RegionMode

_VALID_SCHEDULES = {"fixed", "oscillating", "progressive"}


class ConfigError(ValueError):
    """Raised when a configuration is structurally or scientifically invalid."""


@dataclass
class IntensityConfig:
    enabled: bool = False
    sigma: float = 25.0            # per-pixel noise sigma in native units (HU for CT)
    match_energy: bool = False
    dilation_px: int = 5           # margin applied to the ROI before restricting


@dataclass
class SpatialConfig:
    enabled: bool = False
    max_rotation_deg: float = 15.0
    max_translate_frac: float = 0.06
    scale_range: tuple[float, float] = (0.9, 1.1)
    p_flip_h: float = 0.5
    p_flip_v: float = 0.0
    elastic_alpha: float = 0.0
    elastic_sigma: float = 8.0


@dataclass
class ScheduleConfig:
    kind: str = "fixed"
    min_strength: float = 0.0
    max_strength: float = 1.0
    period: int = 10               # oscillating only
    warmup_frac: float = 0.0       # progressive only


@dataclass
class TrainingConfig:
    epochs: int = 25
    batch_size: int = 8
    lr: float = 3e-4
    image_size: int = 256


@dataclass
class ExperimentConfig:
    name: str = "baseline"
    seed: int = 0
    region_mode: str = "none"
    intensity: IntensityConfig = field(default_factory=IntensityConfig)
    spatial: SpatialConfig = field(default_factory=SpatialConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # ---- derived accessors ----
    @property
    def region_mode_enum(self) -> RegionMode:
        return RegionMode(self.region_mode)

    def validate(self) -> ExperimentConfig:
        """Validate and return self, or raise :class:`ConfigError`."""
        try:
            mode = RegionMode(self.region_mode)
        except ValueError as err:
            raise ConfigError(
                f"region_mode {self.region_mode!r} is not one of "
                f"{[m.value for m in RegionMode]}"
            ) from err

        if self.schedule.kind not in _VALID_SCHEDULES:
            raise ConfigError(
                f"schedule.kind {self.schedule.kind!r} not in {sorted(_VALID_SCHEDULES)}"
            )

        if self.intensity.sigma < 0:
            raise ConfigError("intensity.sigma must be >= 0")
        if self.intensity.dilation_px < 0:
            raise ConfigError("intensity.dilation_px must be >= 0")

        lo, hi = self.spatial.scale_range
        if lo <= 0 or hi <= 0 or lo > hi:
            raise ConfigError(f"spatial.scale_range must be 0 < lo <= hi, got {(lo, hi)}")
        for name_, p in (("p_flip_h", self.spatial.p_flip_h), ("p_flip_v", self.spatial.p_flip_v)):
            if not 0.0 <= p <= 1.0:
                raise ConfigError(f"spatial.{name_} must be in [0, 1], got {p}")

        if self.schedule.min_strength > self.schedule.max_strength:
            raise ConfigError("schedule.min_strength must be <= max_strength")
        if self.schedule.kind == "oscillating" and self.schedule.period < 1:
            raise ConfigError("schedule.period must be >= 1 for oscillating schedule")
        if not 0.0 <= self.schedule.warmup_frac < 1.0:
            raise ConfigError("schedule.warmup_frac must be in [0, 1)")

        if self.training.epochs < 1:
            raise ConfigError("training.epochs must be >= 1")
        if self.training.batch_size < 1:
            raise ConfigError("training.batch_size must be >= 1")

        # Scientific guardrail: foreground/background only affects intensity. Selecting
        # a restricted region with intensity disabled is almost certainly a mistake.
        if mode in (RegionMode.FOREGROUND, RegionMode.BACKGROUND) and not self.intensity.enabled:
            raise ConfigError(
                f"region_mode={mode.value!r} restricts INTENSITY augmentation, but "
                "intensity.enabled is False, so the region would have no effect. "
                "Enable intensity or use region_mode 'none'/'whole'."
            )

        return self

    def to_dict(self) -> dict:
        return asdict(self)


def _coerce(raw: dict) -> ExperimentConfig:
    """Build an ExperimentConfig from a plain dict, coercing nested blocks."""
    raw = dict(raw)
    intensity = IntensityConfig(**raw.pop("intensity", {}) or {})
    spatial_raw = raw.pop("spatial", {}) or {}
    if "scale_range" in spatial_raw:
        spatial_raw["scale_range"] = tuple(spatial_raw["scale_range"])
    spatial = SpatialConfig(**spatial_raw)
    schedule = ScheduleConfig(**raw.pop("schedule", {}) or {})
    training = TrainingConfig(**raw.pop("training", {}) or {})
    unknown = set(raw) - {"name", "seed", "region_mode"}
    if unknown:
        raise ConfigError(f"unknown top-level config keys: {sorted(unknown)}")
    return ExperimentConfig(
        intensity=intensity,
        spatial=spatial,
        schedule=schedule,
        training=training,
        **raw,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load, coerce, and validate a YAML experiment config."""
    path = Path(path)
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} did not parse to a mapping")
    return _coerce(raw).validate()
