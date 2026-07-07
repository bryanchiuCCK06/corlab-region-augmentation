"""Tests for region-restricted intensity augmentation and GT-independence."""

from __future__ import annotations

import numpy as np
import pytest

from corlab_aug.diagnostics import boundary_leakage_score, region_gt_alignment
from corlab_aug.region_augmentation import (
    RegionMode,
    build_leaky_region_for_diagnosis,
    build_region,
    region_intensity_augment,
)


def test_foreground_changes_only_inside_region(square_image, roi_independent, rng):
    region = build_region(RegionMode.FOREGROUND, (64, 64), roi=roi_independent, dilation_px=0)
    out = region_intensity_augment(square_image, region, rng, sigma=0.1)
    changed = np.abs(out - square_image) > 1e-6
    # Everything that changed must lie inside the region.
    assert np.all(region[changed] == 1)
    # And something inside the region did change.
    assert changed.sum() > 0


def test_background_preserves_foreground_region(square_image, roi_independent, rng):
    fg = build_region(RegionMode.FOREGROUND, (64, 64), roi=roi_independent, dilation_px=0)
    bg = build_region(RegionMode.BACKGROUND, (64, 64), roi=roi_independent, dilation_px=0)
    out = region_intensity_augment(square_image, bg, rng, sigma=0.1)
    # Foreground pixels are untouched.
    assert np.allclose(out[fg == 1], square_image[fg == 1])


def test_whole_region_covers_everything(square_image, rng):
    region = build_region(RegionMode.WHOLE, (64, 64))
    assert region.sum() == region.size
    out = region_intensity_augment(square_image, region, rng, sigma=0.05)
    assert np.abs(out - square_image).sum() > 0


def test_none_region_is_empty_and_noop(square_image, rng):
    region = build_region(RegionMode.NONE, (64, 64))
    assert region.sum() == 0
    out = region_intensity_augment(square_image, region, rng, sigma=0.1)
    assert np.array_equal(out, square_image)


def test_augment_never_touches_the_mask(square_image, square_mask, roi_independent, rng):
    region = build_region(RegionMode.FOREGROUND, (64, 64), roi=roi_independent)
    mask_before = square_mask.copy()
    region_intensity_augment(square_image, region, rng, sigma=0.2)
    assert np.array_equal(square_mask, mask_before)


def test_foreground_requires_independent_roi():
    # The whole point: you cannot build a restricted region without supplying an ROI.
    with pytest.raises(ValueError):
        build_region(RegionMode.FOREGROUND, (64, 64), roi=None)
    with pytest.raises(ValueError):
        build_region(RegionMode.BACKGROUND, (64, 64), roi=None)


def test_independent_roi_has_low_gt_alignment(square_mask, roi_independent):
    # An ROI built independently of the label should not trace the label.
    region = build_region(RegionMode.FOREGROUND, (64, 64), roi=roi_independent, dilation_px=0)
    gt_region = build_leaky_region_for_diagnosis(square_mask, dilation_px=0)
    indep_align = region_gt_alignment(region, square_mask)
    leaky_align = region_gt_alignment(gt_region, square_mask)
    # The GT-derived region aligns perfectly; the independent one much less so.
    assert leaky_align == pytest.approx(1.0)
    assert indep_align < leaky_align


def test_additive_noise_does_not_concentrate_on_boundary(square_image, roi_independent, rng):
    region = build_region(RegionMode.FOREGROUND, (64, 64), roi=roi_independent, dilation_px=2)
    out = region_intensity_augment(square_image, region, rng, sigma=0.1)
    score = boundary_leakage_score(square_image, out, region)
    # Interior-filling additive noise spreads roughly evenly: score near 1, not >> 1.
    assert 0.5 < score < 1.6


def test_matched_energy_raises_sigma_for_small_region(rng):
    img = np.zeros((100, 100), np.float32)
    small = np.zeros((100, 100), np.uint8)
    small[48:52, 48:52] = 1  # 16 px out of 10000

    per_pixel = region_intensity_augment(
        img.copy(), small, np.random.RandomState(0), sigma=1.0, match_energy=False
    )
    matched = region_intensity_augment(
        img.copy(), small, np.random.RandomState(0), sigma=1.0, match_energy=True
    )
    # Matched energy concentrates far more per-pixel noise into the tiny region.
    assert np.abs(matched[small == 1]).mean() > np.abs(per_pixel[small == 1]).mean()


def test_region_shape_mismatch_raises(rng):
    img = np.zeros((64, 64), np.float32)
    with pytest.raises(ValueError):
        region_intensity_augment(img, np.ones((32, 32), np.uint8), rng, sigma=0.1)


def test_dilation_grows_foreground(roi_independent):
    r0 = build_region(RegionMode.FOREGROUND, (64, 64), roi=roi_independent, dilation_px=0)
    r5 = build_region(RegionMode.FOREGROUND, (64, 64), roi=roi_independent, dilation_px=5)
    assert r5.sum() > r0.sum()
