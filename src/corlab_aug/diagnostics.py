"""Diagnostics for the two things that can quietly invalidate this experiment:

1. Whether foreground and background are spatially separable enough for the
   foreground/background conditions to be meaningfully different
   (:func:`patch_mix_fraction`) — carried over from both prototype notebooks.

2. Whether region-restricted intensity augmentation leaves a boundary artifact that
   traces a mask edge, which a model could exploit as a label proxy
   (:func:`boundary_leakage_score`).

These are measurements, not proofs. A low leakage score does not prove the absence
of an exploitable cue; it only quantifies one obvious mechanism.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


def patch_mix_fraction(mask: np.ndarray, patch: int, fov: np.ndarray | None = None) -> float:
    """Fraction of ``patch``x``patch`` tiles containing both fg and bg pixels.

    High values mean foreground and background are interdigitated (as with retinal
    vessels), so foreground-only and background-only augmentation hit overlapping
    receptive fields and will tend to produce similar models. Low values (compact
    lesions/organs) mean the conditions are cleanly separable. Optional ``fov``
    restricts counting to in-field tiles.
    """
    h, w = mask.shape
    both = tot = 0
    for y in range(0, h - patch + 1, patch):
        for x in range(0, w - patch + 1, patch):
            if fov is not None and fov[y : y + patch, x : x + patch].mean() < 0.5:
                continue
            p = mask[y : y + patch, x : x + patch]
            tot += 1
            if p.any() and (p == 0).any():
                both += 1
    return (both / tot) if tot else float("nan")


def region_boundary(region: np.ndarray) -> np.ndarray:
    """Boundary pixels of a binary region (region minus its erosion)."""
    r = region.astype(bool)
    interior = binary_erosion(r, iterations=1, border_value=0)
    return (r & ~interior).astype(np.uint8)


def boundary_leakage_score(
    original: np.ndarray,
    augmented: np.ndarray,
    region: np.ndarray,
    *,
    band_px: int = 2,
) -> float:
    """Quantify whether augmentation concentrates its change at the region boundary.

    Compares the mean absolute change in a thin band around the region boundary to the
    mean absolute change in the region **interior**:

        score = mean|Δ| over boundary band  /  mean|Δ| over interior

    - Additive noise that fills the interior perturbs boundary and interior about
      equally, so the score is near 1 (no boundary-tracing artifact from the values).
    - A hard compositing edge or a feathered blend that alters mainly a rim leaves the
      interior nearly unchanged, so the score is large — the exploitable artifact that
      traces the region outline.

    Returns ``nan`` if the region has no resolvable interior (too small to score).

    Note: this measures one obvious mechanism (a boundary step in the *mean* signal).
    It does not detect a variance/texture discontinuity, and a low score does not prove
    the absence of an exploitable cue.
    """
    diff = np.abs(augmented.astype(np.float64) - original.astype(np.float64))
    if diff.ndim == 3:
        diff = diff.mean(axis=-1)

    r = region.astype(bool)
    boundary = region_boundary(region).astype(bool)
    if band_px > 1:
        boundary = binary_dilation(boundary, iterations=band_px - 1) & r
    interior = binary_erosion(r, iterations=band_px + 1, border_value=0)

    if boundary.sum() == 0 or interior.sum() == 0:
        return float("nan")

    mean_boundary = diff[boundary].mean()
    mean_interior = diff[interior].mean()
    if mean_interior < 1e-12:
        # Interior essentially untouched while the boundary changed: maximal leakage.
        return float("inf") if mean_boundary > 1e-12 else 0.0
    return float(mean_boundary / mean_interior)


def region_gt_alignment(region: np.ndarray, gt_mask: np.ndarray) -> float:
    """IoU between the augmentation region's boundary neighborhood and the GT mask.

    High alignment is the *risk indicator*: it means the region was (perhaps
    inadvertently) derived from the label. An ROI derived independently of the GT
    should score low even when it happens to cover the same organ.
    """
    r = region.astype(bool)
    g = gt_mask.astype(bool)
    union = (r | g).sum()
    if union == 0:
        return 0.0
    return float((r & g).sum() / union)
