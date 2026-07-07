"""End-to-end smoke test on synthetic data.

Purpose is software validation only — it proves the pieces connect:

    synthetic image+mask
    -> config validation
    -> schedule-driven strength
    -> paired spatial transform (image + mask together)
    -> region-aware intensity augmentation (region independent of GT)
    -> a trivial learner + Dice metric

It asserts nothing about medical performance.
"""

from __future__ import annotations

import numpy as np
import pytest

from corlab_aug.config import ExperimentConfig, IntensityConfig, ScheduleConfig, SpatialConfig
from corlab_aug.metrics import dice_score
from corlab_aug.region_augmentation import RegionMode, build_region, region_intensity_augment
from corlab_aug.reproducibility import seed_everything
from corlab_aug.schedules import progressive_schedule
from corlab_aug.transforms import paired_spatial, sample_spatial_params


def _synthetic_case(seed=0):
    rng = np.random.RandomState(seed)
    img = rng.normal(0.3, 0.05, size=(48, 48)).astype(np.float32)
    mask = np.zeros((48, 48), np.uint8)
    mask[18:30, 18:30] = 1
    img[mask == 1] += 0.5  # object is brighter than background
    roi = np.zeros((48, 48), np.uint8)  # independent ROI, offset from the label
    roi[12:36, 12:40] = 1
    return np.clip(img, 0, 1), mask, roi


def test_smoke_pipeline_runs():
    seed_everything(0)
    cfg = ExperimentConfig(
        name="smoke",
        region_mode="foreground",
        intensity=IntensityConfig(enabled=True, sigma=0.05, dilation_px=2),
        spatial=SpatialConfig(enabled=True, elastic_alpha=2.0),
        schedule=ScheduleConfig(kind="progressive", min_strength=0.0, max_strength=1.0),
    ).validate()

    img, mask, roi = _synthetic_case()
    rng = np.random.RandomState(0)
    total_epochs = 4
    dices = []

    for epoch in range(total_epochs):
        strength = progressive_schedule(epoch, total_epochs)

        # 1) paired spatial transform (image + mask move together)
        params = sample_spatial_params(
            img.shape, rng, elastic_alpha=cfg.spatial.elastic_alpha
        )
        aug_img, aug_mask = paired_spatial(img, mask, params)

        # 2) region-aware intensity augmentation, region independent of GT
        region = build_region(
            cfg.region_mode_enum, aug_img.shape, roi=roi, dilation_px=cfg.intensity.dilation_px
        )
        aug_img = region_intensity_augment(
            aug_img, region, rng, sigma=cfg.intensity.sigma * strength
        )

        # 3) trivial "learner": threshold at the mean, predict foreground
        pred = (aug_img > aug_img.mean() + 0.15).astype(np.uint8)
        d = dice_score(pred, aug_mask)
        dices.append(d)

    assert len(dices) == total_epochs
    assert all(np.isfinite(dices))
    # The bright square is separable, so the trivial learner should do better than chance.
    assert max(dices) > 0.2


def test_smoke_pipeline_all_conditions_flow():
    img, mask, roi = _synthetic_case()
    rng = np.random.RandomState(1)
    for mode in [RegionMode.NONE, RegionMode.WHOLE, RegionMode.FOREGROUND, RegionMode.BACKGROUND]:
        kwargs = {"roi": roi} if mode in (RegionMode.FOREGROUND, RegionMode.BACKGROUND) else {}
        region = build_region(mode, img.shape, **kwargs)
        out = region_intensity_augment(img, region, rng, sigma=0.05)
        assert out.shape == img.shape
        assert np.isfinite(out).all()
        # mask is never modified by intensity augmentation
        assert mask.sum() == 144


def test_optional_torch_step():
    torch = pytest.importorskip("torch")
    # One optimizer step on a 1x1 conv proves the numpy arrays feed a real model.
    img, mask, _ = _synthetic_case()
    x = torch.from_numpy(img[None, None]).float()
    y = torch.from_numpy(mask[None, None]).float()
    model = torch.nn.Conv2d(1, 1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    before = loss_fn(model(x), y).item()
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
    after = loss_fn(model(x), y).item()
    assert np.isfinite(before) and np.isfinite(after)
