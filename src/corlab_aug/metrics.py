"""Segmentation metrics used for evaluation.

Kept minimal and framework-free (numpy in, floats out) so they can be used both in
the torch training loop and in CPU-only tests. Both prototype notebooks used the
same confusion-count definition of Dice; this is that definition, deduplicated.
"""

from __future__ import annotations

import numpy as np


def binary_confusion(pred: np.ndarray, target: np.ndarray) -> dict[str, int]:
    """True/false positive/negative counts for binary masks."""
    p = pred.astype(bool)
    t = target.astype(bool)
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    tn = int((~p & ~t).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    """Dice overlap coefficient for two binary masks.

    Two empty masks are defined as perfectly overlapping (Dice = 1.0), which matters
    for tumor-free slices; callers that only want tumor-bearing slices should filter
    before calling.
    """
    c = binary_confusion(pred, target)
    denom = 2 * c["tp"] + c["fp"] + c["fn"]
    if denom == 0:
        return 1.0
    return (2 * c["tp"] + eps) / (denom + eps)
