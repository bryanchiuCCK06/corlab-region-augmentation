"""Region-restricted **intensity** augmentation.

This is where the experiment's independent variable lives: *where* intensity
perturbation is applied. Two design rules, both motivated by
docs/FAILURE_ANALYSIS.md:

1. **Only intensity is restricted to a region.** Spatial transforms are handled by
   :mod:`corlab_aug.transforms` and always cover the whole array.

2. **The region is derived independently of the ground-truth mask** by default.
   Deriving it from the GT mask makes the augmentation boundary trace the label,
   which a model can exploit as a proxy for the target (the "boundary leakage" /
   "augmentation-support leakage" failure). :func:`build_region` therefore takes an
   explicit ``roi`` (e.g. a liver window or a provided organ ROI) rather than the
   label.

The GT-derived region is still reachable — but only through
:func:`build_leaky_region_for_diagnosis`, whose name makes clear it exists to
*demonstrate* the failure, not to train with it.
"""

from __future__ import annotations

import math
from enum import Enum

import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure, iterate_structure


class RegionMode(str, Enum):
    """Which region intensity augmentation is applied to."""

    NONE = "none"
    WHOLE = "whole"
    FOREGROUND = "foreground"
    BACKGROUND = "background"


def _disk_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary dilation by an approximately circular structuring element."""
    if radius <= 0:
        return mask.astype(np.uint8)
    struct = iterate_structure(generate_binary_structure(2, 1), radius)
    return binary_dilation(mask.astype(bool), structure=struct).astype(np.uint8)


def build_region(
    mode: RegionMode,
    shape: tuple[int, int],
    *,
    roi: np.ndarray | None = None,
    dilation_px: int = 5,
) -> np.ndarray:
    """Construct the binary region for a given mode.

    ``roi`` is a foreground region-of-interest that is **independent of the GT mask**:
    for CT liver work this is intended to be an anatomical ROI (e.g. a coarse liver
    window or a separately-produced organ mask), not the tumor label. When ``roi`` is
    ``None``, FOREGROUND/BACKGROUND cannot be built and a ``ValueError`` is raised —
    this is deliberate, so callers cannot silently fall back to a GT-derived region.

    Returns a uint8 array of the given ``shape`` with values in {0, 1}.
    """
    h, w = shape
    if mode == RegionMode.NONE:
        return np.zeros((h, w), dtype=np.uint8)
    if mode == RegionMode.WHOLE:
        return np.ones((h, w), dtype=np.uint8)

    if roi is None:
        raise ValueError(
            f"mode={mode.value!r} requires an explicit `roi` derived independently of "
            "the ground-truth mask. Passing the label here reintroduces boundary leakage."
        )
    if roi.shape != (h, w):
        raise ValueError(f"roi shape {roi.shape} does not match {shape}")

    fg = _disk_dilate(roi, dilation_px)
    if mode == RegionMode.FOREGROUND:
        return fg
    if mode == RegionMode.BACKGROUND:
        return (1 - fg).astype(np.uint8)
    raise ValueError(f"unknown mode {mode!r}")


def build_leaky_region_for_diagnosis(
    gt_mask: np.ndarray, dilation_px: int = 5
) -> np.ndarray:
    """Build a foreground region **from the GT mask** — for leakage diagnostics only.

    Never call this on a training path. It is provided so that ``diagnostics`` can
    quantify how strongly a GT-traced augmentation boundary leaks the label.
    """
    return _disk_dilate(gt_mask, dilation_px)


def _matched_energy_sigma(
    region: np.ndarray, base_sigma: float, cap: float
) -> float:
    """Rescale per-pixel sigma so total injected energy matches whole-image noise.

    total energy E = N_pixels * sigma^2. To match the whole array's energy inside a
    smaller region of ``n_region`` pixels: sigma_region = base_sigma * sqrt(N / n_region).
    Capped to avoid absurd values for tiny regions (which is exactly what erased the
    tumor in the earlier CT experiment when matched energy was used on a ~1% target).
    """
    n_total = region.size
    n_region = max(int(region.sum()), 1)
    sigma = base_sigma * math.sqrt(n_total / n_region)
    return min(sigma, cap)


def region_intensity_augment(
    image: np.ndarray,
    region: np.ndarray,
    rng: np.random.RandomState,
    *,
    sigma: float,
    match_energy: bool = False,
    energy_sigma_cap: float = 6.0 * 25.0,
) -> np.ndarray:
    """Add Gaussian noise to ``image`` inside ``region`` only.

    ``sigma`` is the per-pixel noise standard deviation, in the image's native units
    (HU for CT, [0, 1] for normalized images). With ``match_energy=False`` (the
    default) the same per-pixel sigma is used regardless of region size — the correct
    choice for low-coverage foregrounds, where matched energy blows up the sigma and
    destroys the target. ``match_energy=True`` rescales sigma to equalize total noise
    energy across regions instead.

    The image is copied; the mask/label is never touched here.
    """
    if image.shape[:2] != region.shape:
        raise ValueError(
            f"image spatial dims {image.shape[:2]} != region {region.shape}"
        )

    if region.sum() == 0:
        return image.copy()

    eff_sigma = (
        _matched_energy_sigma(region, sigma, energy_sigma_cap)
        if match_energy
        else sigma
    )

    noise = rng.normal(0.0, eff_sigma, size=image.shape).astype(np.float32)
    region_mask = (region > 0)
    if image.ndim == 3:
        region_mask = region_mask[..., None]
    out = image + noise * region_mask
    return out.astype(image.dtype)
