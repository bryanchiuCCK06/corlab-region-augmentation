"""Mask integrity: labels stay valid through spatial transforms."""

from __future__ import annotations

import numpy as np
import pytest

from corlab_aug.transforms import SpatialParams, paired_spatial


def test_binary_mask_stays_binary(square_image, square_mask):
    _, out = paired_spatial(square_image, square_mask, SpatialParams(angle_deg=22, scale=1.15))
    assert set(np.unique(out)).issubset({0, 1})


def test_multiclass_ids_preserved(multiclass_mask):
    img = multiclass_mask.astype(np.float32)
    _, out = paired_spatial(img, multiclass_mask, SpatialParams(angle_deg=18))
    # Nearest-neighbor must not invent new label ids.
    assert set(np.unique(out)).issubset(set(np.unique(multiclass_mask)))


def test_no_fractional_labels(multiclass_mask):
    img = multiclass_mask.astype(np.float32)
    _, out = paired_spatial(img, multiclass_mask, SpatialParams(angle_deg=9.3, scale=0.93))
    assert np.all(out == out.astype(int))


def test_no_nan_or_inf(square_image, square_mask):
    out_img, out_mask = paired_spatial(
        square_image, square_mask, SpatialParams(angle_deg=30, scale=1.2)
    )
    assert np.isfinite(out_img).all()
    assert np.isfinite(out_mask).all()


def test_empty_mask_stays_empty(square_image):
    empty = np.zeros((64, 64), np.uint8)
    _, out = paired_spatial(square_image, empty, SpatialParams(angle_deg=30))
    assert out.sum() == 0


def test_full_mask_mostly_preserved():
    full = np.ones((64, 64), np.uint8)
    img = full.astype(np.float32)
    _, out = paired_spatial(img, full, SpatialParams(scale=1.0))
    assert out.sum() == full.sum()


def test_tiny_foreground_survives_identity():
    m = np.zeros((64, 64), np.uint8)
    m[32, 32] = 1
    _, out = paired_spatial(m.astype(np.float32), m, SpatialParams())
    assert out.sum() == 1


def test_dtype_preserved(square_image, square_mask):
    out_img, out_mask = paired_spatial(square_image, square_mask, SpatialParams(angle_deg=5))
    assert out_img.dtype == square_image.dtype
    assert out_mask.dtype == square_mask.dtype


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32])
def test_various_mask_dtypes(square_image, dtype):
    mask = (square_image > 0.5).astype(dtype)
    _, out = paired_spatial(square_image, mask, SpatialParams(angle_deg=12))
    assert out.dtype == dtype
