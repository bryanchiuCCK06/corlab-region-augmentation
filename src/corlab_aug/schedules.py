"""Augmentation strength schedules over training epochs.

These are **new** relative to the prototype notebooks, which applied a fixed
augmentation strength every epoch. They implement the mitigation proposed in the
supervisor meeting notes: start with little/no augmentation and ramp it in, so the
model cannot immediately learn *where* the perturbation is as a proxy for the label
(the boundary-leakage failure mode). Because they are new, they are marked in
docs/EXPERIMENT_HISTORY.md as requiring empirical validation.

Each schedule maps an epoch to a multiplier in ``[min_strength, max_strength]`` that
callers multiply into the noise sigma (or any augmentation magnitude).

All schedules validate ``epoch`` and ``total_epochs`` and return the endpoints
exactly at the boundaries.
"""

from __future__ import annotations

import math


def _validate(epoch: int, total_epochs: int) -> None:
    if total_epochs < 1:
        raise ValueError(f"total_epochs must be >= 1, got {total_epochs}")
    if not (0 <= epoch < total_epochs):
        raise ValueError(f"epoch must be in [0, {total_epochs}), got {epoch}")


def fixed_schedule(epoch: int, total_epochs: int, *, strength: float = 1.0) -> float:
    """Constant strength every epoch (the notebooks' implicit behavior)."""
    _validate(epoch, total_epochs)
    return float(strength)


def progressive_schedule(
    epoch: int,
    total_epochs: int,
    *,
    min_strength: float = 0.0,
    max_strength: float = 1.0,
    warmup_frac: float = 0.0,
) -> float:
    """Monotonically ramp strength from ``min`` to ``max``.

    ``warmup_frac`` holds strength at ``min_strength`` for the first fraction of
    training before ramping. With a single epoch, returns ``min_strength``.
    """
    _validate(epoch, total_epochs)
    if not 0.0 <= warmup_frac < 1.0:
        raise ValueError(f"warmup_frac must be in [0, 1), got {warmup_frac}")
    if total_epochs == 1:
        return float(min_strength)

    warmup_epochs = int(round(warmup_frac * (total_epochs - 1)))
    if epoch <= warmup_epochs:
        return float(min_strength)

    span = (total_epochs - 1) - warmup_epochs
    t = (epoch - warmup_epochs) / span  # 0..1
    return float(min_strength + t * (max_strength - min_strength))


def oscillating_schedule(
    epoch: int,
    total_epochs: int,
    *,
    min_strength: float = 0.0,
    max_strength: float = 1.0,
    period: int = 10,
) -> float:
    """Cosine oscillation between ``min`` and ``max`` with the given period (epochs).

    Starts at ``min_strength`` at epoch 0, reaches ``max_strength`` at half a period.
    """
    _validate(epoch, total_epochs)
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    # (1 - cos)/2 goes 0 -> 1 -> 0 over one period; starts at min at epoch 0.
    phase = 2.0 * math.pi * (epoch % period) / period
    frac = (1.0 - math.cos(phase)) / 2.0
    return float(min_strength + frac * (max_strength - min_strength))
