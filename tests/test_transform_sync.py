"""Regression tests for image-mask synchronization.

These are the direct guard against the desynchronization failure: a transform that
moves image pixels must move the mask identically. We check actual geometry
(centroid, bounding box, overlap), not just output shape.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from corlab_aug.transforms import (
    SpatialParams,
    paired_spatial,
    sample_spatial_params,
)


def _centroid(a):
    return np.array(ndimage.center_of_mass(a > 0.5))


def _bbox(a):
    ys, xs = np.where(a > 0.5)
    return (ys.min(), ys.max(), xs.min(), xs.max())


@pytest.mark.parametrize(
    "params",
    [
        SpatialParams(angle_deg=30),
        SpatialParams(angle_deg=-45),
        SpatialParams(translate=(6, -8)),
        SpatialParams(scale=1.3),
        SpatialParams(scale=0.7),
        SpatialParams(flip_h=True),
        SpatialParams(flip_v=True),
        SpatialParams(angle_deg=20, translate=(4, 4), scale=1.1, flip_h=True),
    ],
)
def test_image_and_mask_move_together(square_image, square_mask, params):
    out_img, out_mask = paired_spatial(square_image, square_mask, params)

    # The image-derived foreground (thresholded) and the transported mask must have
    # near-identical centroids: they underwent the same coordinate map.
    ci = _centroid(out_img)
    cm = _centroid(out_mask)
    assert np.linalg.norm(ci - cm) < 1.0, f"centroid drift {np.linalg.norm(ci - cm):.3f}px"


@pytest.mark.parametrize(
    "params",
    [
        SpatialParams(angle_deg=25),
        SpatialParams(translate=(5, 5)),
        SpatialParams(scale=1.2),
    ],
)
def test_bounding_boxes_match(square_image, square_mask, params):
    out_img, out_mask = paired_spatial(square_image, square_mask, params)
    bi = _bbox(out_img)
    bm = _bbox(out_mask)
    assert max(abs(a - b) for a, b in zip(bi, bm, strict=True)) <= 1


def test_dice_overlap_high_after_transform(square_image, square_mask):
    params = SpatialParams(angle_deg=15, translate=(3, -3), scale=1.05)
    out_img, out_mask = paired_spatial(square_image, square_mask, params)
    img_fg = (out_img > 0.5).astype(np.uint8)
    inter = (img_fg & out_mask).sum()
    dice = 2 * inter / (img_fg.sum() + out_mask.sum() + 1e-7)
    assert dice > 0.9


def test_elastic_keeps_alignment(square_image, square_mask):
    rng = np.random.RandomState(3)
    params = sample_spatial_params((64, 64), rng, elastic_alpha=6.0)
    out_img, out_mask = paired_spatial(square_image, square_mask, params)
    assert np.linalg.norm(_centroid(out_img) - _centroid(out_mask)) < 1.0


def test_border_touching_object(border_mask):
    img = border_mask.astype(np.float32)
    params = SpatialParams(translate=(5, 5))  # push further off the top-left corner
    out_img, out_mask = paired_spatial(img, border_mask, params)
    # Whatever survives, image fg and mask must still coincide.
    if out_mask.sum() > 0:
        assert np.linalg.norm(_centroid(out_img) - _centroid(out_mask)) < 1.0


def test_asymmetric_shape_dims_preserved():
    img = np.zeros((40, 64), np.float32)
    mask = np.zeros((40, 64), np.uint8)
    img[10:20, 30:40] = 1.0
    mask[10:20, 30:40] = 1
    out_img, out_mask = paired_spatial(img, mask, SpatialParams(angle_deg=10))
    assert out_img.shape == (40, 64)
    assert out_mask.shape == (40, 64)


def test_multichannel_image_supported(square_mask):
    img = np.zeros((64, 64, 3), np.float32)
    img[20:36, 40:52, :] = 1.0
    out_img, out_mask = paired_spatial(img, square_mask, SpatialParams(angle_deg=20))
    assert out_img.shape == (64, 64, 3)
    assert out_mask.shape == (64, 64)


def test_same_params_are_deterministic(square_image, square_mask):
    p = SpatialParams(angle_deg=17, translate=(2, -2), scale=1.1)
    a1 = paired_spatial(square_image, square_mask, p)
    a2 = paired_spatial(square_image, square_mask, p)
    assert np.array_equal(a1[0], a2[0])
    assert np.array_equal(a1[1], a2[1])


def test_same_seed_same_params_different_seed_differs():
    r1 = np.random.RandomState(1)
    r2 = np.random.RandomState(1)
    r3 = np.random.RandomState(2)
    p1 = sample_spatial_params((64, 64), r1, elastic_alpha=4.0)
    p2 = sample_spatial_params((64, 64), r2, elastic_alpha=4.0)
    p3 = sample_spatial_params((64, 64), r3, elastic_alpha=4.0)
    assert p1.angle_deg == p2.angle_deg
    assert np.array_equal(p1.elastic_dy, p2.elastic_dy)
    assert p1.angle_deg != p3.angle_deg


def test_mask_interpolation_is_nearest(square_mask):
    # After a fractional-pixel transform the mask must remain strictly {0,1};
    # a bilinear resample would introduce intermediate values.
    _, out_mask = paired_spatial(
        square_mask.astype(np.float32), square_mask, SpatialParams(angle_deg=13.7, scale=1.07)
    )
    assert set(np.unique(out_mask)).issubset({0, 1})


def test_shape_mismatch_raises(square_image):
    bad_mask = np.zeros((32, 32), np.uint8)
    with pytest.raises(ValueError):
        paired_spatial(square_image, bad_mask, SpatialParams())


def test_non_2d_mask_raises(square_image):
    with pytest.raises(ValueError):
        paired_spatial(square_image, np.zeros((64, 64, 1), np.uint8), SpatialParams())
