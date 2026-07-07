"""Paired spatial transforms.

This module exists to make one class of bug structurally impossible: applying a
different spatial transform to an image than to its segmentation mask. In the
original CT prototype, geometric warping moved image pixels while the label was
returned unchanged, so every geometric training pair was misaligned on the tumor
(docs/FAILURE_ANALYSIS.md, "Image-mask desynchronization").

The contract here:

1. Spatial parameters are sampled **once** (:func:`sample_spatial_params`).
2. The **same** coordinate map resamples both arrays (:func:`paired_spatial`).
3. The image is resampled with linear interpolation; the mask with nearest-neighbor,
   so labels stay integer-valued.
4. Spatial transforms are applied to the **whole** array. They are never restricted
   to a region — region restriction is an intensity-only concept (see
   ``region_augmentation``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass
class SpatialParams:
    """A single realized spatial transform, shared by image and mask.

    Angles are degrees; translations are pixels; scale is a multiplicative factor.
    ``elastic_dy`` / ``elastic_dx`` are per-pixel displacement fields (or ``None``).
    """

    angle_deg: float = 0.0
    translate: tuple[float, float] = (0.0, 0.0)  # (ty, tx)
    scale: float = 1.0
    flip_h: bool = False
    flip_v: bool = False
    elastic_dy: np.ndarray | None = None
    elastic_dx: np.ndarray | None = None


def sample_spatial_params(
    shape: tuple[int, int],
    rng: np.random.RandomState,
    *,
    max_rotation_deg: float = 15.0,
    max_translate_frac: float = 0.06,
    scale_range: tuple[float, float] = (0.9, 1.1),
    p_flip_h: float = 0.5,
    p_flip_v: float = 0.0,
    elastic_alpha: float = 0.0,
    elastic_sigma: float = 8.0,
) -> SpatialParams:
    """Sample one spatial transform.

    ``elastic_alpha == 0`` disables elastic warping. ``p_flip_v`` defaults to 0
    because vertical flips are anatomically implausible for axial abdominal CT;
    callers can enable it explicitly.
    """
    h, w = shape
    angle = float(rng.uniform(-max_rotation_deg, max_rotation_deg))
    ty = float(rng.uniform(-max_translate_frac, max_translate_frac) * h)
    tx = float(rng.uniform(-max_translate_frac, max_translate_frac) * w)
    scale = float(rng.uniform(*scale_range))
    flip_h = bool(rng.rand() < p_flip_h)
    flip_v = bool(rng.rand() < p_flip_v)

    dy = dx = None
    if elastic_alpha > 0:
        dy = gaussian_filter(
            (rng.rand(h, w) * 2 - 1).astype(np.float32), elastic_sigma
        ) * elastic_alpha
        dx = gaussian_filter(
            (rng.rand(h, w) * 2 - 1).astype(np.float32), elastic_sigma
        ) * elastic_alpha

    return SpatialParams(
        angle_deg=angle,
        translate=(ty, tx),
        scale=scale,
        flip_h=flip_h,
        flip_v=flip_v,
        elastic_dy=dy,
        elastic_dx=dx,
    )


def _source_coords(shape: tuple[int, int], p: SpatialParams) -> np.ndarray:
    """Map each output pixel to its source coordinate (dest -> src).

    Returns an array of shape (2, H, W): [source_y, source_x].
    """
    h, w = shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    yy = yy.astype(np.float32)
    xx = xx.astype(np.float32)

    # Undo translation (dest = src + t  ->  src = dest - t).
    y0 = yy - p.translate[0] - cy
    x0 = xx - p.translate[1] - cx

    # Undo scale.
    y0 = y0 / p.scale
    x0 = x0 / p.scale

    # Undo rotation: apply the inverse rotation R(-theta).
    theta = math.radians(p.angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    yr = cos_t * y0 + sin_t * x0
    xr = -sin_t * y0 + cos_t * x0

    src_y = yr + cy
    src_x = xr + cx

    # Elastic displacement (added in source space; identical field for both arrays).
    if p.elastic_dy is not None:
        src_y = src_y + p.elastic_dy
        src_x = src_x + p.elastic_dx

    # Flips, expressed as a coordinate reflection so they compose with everything else.
    if p.flip_h:
        src_x = (w - 1) - src_x
    if p.flip_v:
        src_y = (h - 1) - src_y

    return np.stack([src_y, src_x], axis=0)


def paired_spatial(
    image: np.ndarray,
    mask: np.ndarray,
    params: SpatialParams,
    *,
    image_fill: float = 0.0,
    mask_fill: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the same spatial transform to ``image`` and ``mask``.

    The image is resampled with bilinear interpolation (``order=1``) and the mask
    with nearest-neighbor (``order=0``) so label values are preserved exactly.

    ``image`` may be (H, W) or (H, W, C); ``mask`` must be (H, W).
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D (H, W); got shape {mask.shape}")
    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"image and mask spatial dims must match; got {image.shape[:2]} vs {mask.shape}"
        )

    coords = _source_coords(mask.shape, params)

    if image.ndim == 2:
        out_img = map_coordinates(
            image, coords, order=1, mode="constant", cval=image_fill
        )
    elif image.ndim == 3:
        chans = [
            map_coordinates(
                image[..., c], coords, order=1, mode="constant", cval=image_fill
            )
            for c in range(image.shape[2])
        ]
        out_img = np.stack(chans, axis=-1)
    else:
        raise ValueError(f"image must be 2D or 3D; got shape {image.shape}")

    out_mask = map_coordinates(
        mask, coords, order=0, mode="constant", cval=mask_fill
    ).astype(mask.dtype)

    return out_img.astype(image.dtype), out_mask
