"""Configuration loading and validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from corlab_aug.config import (
    ConfigError,
    ExperimentConfig,
    IntensityConfig,
    _coerce,
    load_config,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "name", ["baseline.yaml", "whole_image.yaml", "foreground.yaml", "background.yaml"]
)
def test_shipped_configs_are_valid(name):
    cfg = load_config(CONFIG_DIR / name)
    assert isinstance(cfg, ExperimentConfig)


def test_region_mode_enum_accessor():
    cfg = load_config(CONFIG_DIR / "foreground.yaml")
    assert cfg.region_mode_enum.value == "foreground"


def test_invalid_region_mode_raises():
    with pytest.raises(ConfigError):
        _coerce({"region_mode": "sideways"}).validate()


def test_invalid_schedule_kind_raises():
    with pytest.raises(ConfigError):
        _coerce({"schedule": {"kind": "spiral"}}).validate()


def test_foreground_without_intensity_raises():
    # region_mode restricts intensity; if intensity is off the region is a no-op.
    cfg = _coerce({"region_mode": "foreground", "intensity": {"enabled": False}})
    with pytest.raises(ConfigError):
        cfg.validate()


def test_negative_sigma_raises():
    with pytest.raises(ConfigError):
        _coerce({"intensity": {"enabled": True, "sigma": -1.0}}).validate()


def test_bad_scale_range_raises():
    with pytest.raises(ConfigError):
        _coerce({"spatial": {"scale_range": [1.2, 0.9]}}).validate()


def test_bad_flip_prob_raises():
    with pytest.raises(ConfigError):
        _coerce({"spatial": {"p_flip_h": 1.5}}).validate()


def test_min_greater_than_max_strength_raises():
    with pytest.raises(ConfigError):
        _coerce({"schedule": {"min_strength": 1.0, "max_strength": 0.5}}).validate()


def test_zero_epochs_raises():
    with pytest.raises(ConfigError):
        _coerce({"training": {"epochs": 0}}).validate()


def test_unknown_top_level_key_raises():
    with pytest.raises(ConfigError):
        _coerce({"whoops": 1})


def test_scale_range_coerced_to_tuple(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "region_mode": "whole",
                "intensity": {"enabled": True},
                "spatial": {"enabled": True, "scale_range": [0.8, 1.2]},
            }
        )
    )
    cfg = load_config(p)
    assert cfg.spatial.scale_range == (0.8, 1.2)


def test_roundtrip_to_dict():
    cfg = ExperimentConfig(intensity=IntensityConfig(enabled=True), region_mode="whole").validate()
    d = cfg.to_dict()
    assert d["region_mode"] == "whole"
    assert d["intensity"]["enabled"] is True
