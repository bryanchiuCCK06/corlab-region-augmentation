"""Tests for fixed / oscillating / progressive schedules."""

from __future__ import annotations

import pytest

from corlab_aug.schedules import (
    fixed_schedule,
    oscillating_schedule,
    progressive_schedule,
)


def test_fixed_is_constant():
    vals = [fixed_schedule(e, 10, strength=0.7) for e in range(10)]
    assert all(v == 0.7 for v in vals)


def test_progressive_endpoints():
    assert progressive_schedule(0, 10, min_strength=0.0, max_strength=1.0) == 0.0
    assert progressive_schedule(9, 10, min_strength=0.0, max_strength=1.0) == 1.0


def test_progressive_is_monotonic():
    vals = [progressive_schedule(e, 20, min_strength=0.1, max_strength=0.9) for e in range(20)]
    assert all(b >= a for a, b in zip(vals, vals[1:], strict=False))


def test_progressive_warmup_holds_min():
    # With 30% warmup over 10 epochs, the first few epochs stay at min.
    v0 = progressive_schedule(0, 10, warmup_frac=0.3)
    v2 = progressive_schedule(2, 10, warmup_frac=0.3)
    assert v0 == 0.0 and v2 == 0.0
    assert progressive_schedule(9, 10, warmup_frac=0.3) == 1.0


def test_progressive_single_epoch_returns_min():
    assert progressive_schedule(0, 1, min_strength=0.2, max_strength=1.0) == 0.2


def test_oscillating_starts_at_min():
    v = oscillating_schedule(0, 40, min_strength=0.0, max_strength=1.0, period=10)
    assert v == pytest.approx(0.0)


def test_oscillating_reaches_max_at_half_period():
    v = oscillating_schedule(5, 40, min_strength=0.0, max_strength=1.0, period=10)
    assert v == pytest.approx(1.0)


def test_oscillating_is_periodic():
    a = oscillating_schedule(3, 40, period=10)
    b = oscillating_schedule(13, 40, period=10)
    assert a == pytest.approx(b)


def test_oscillating_within_bounds():
    for e in range(40):
        v = oscillating_schedule(e, 40, min_strength=0.2, max_strength=0.8, period=7)
        assert 0.2 - 1e-9 <= v <= 0.8 + 1e-9


@pytest.mark.parametrize("fn", [fixed_schedule, progressive_schedule, oscillating_schedule])
def test_epoch_out_of_range_raises(fn):
    with pytest.raises(ValueError):
        fn(10, 10)
    with pytest.raises(ValueError):
        fn(-1, 10)


@pytest.mark.parametrize("fn", [fixed_schedule, progressive_schedule, oscillating_schedule])
def test_zero_total_epochs_raises(fn):
    with pytest.raises(ValueError):
        fn(0, 0)


def test_progressive_bad_warmup_raises():
    with pytest.raises(ValueError):
        progressive_schedule(0, 10, warmup_frac=1.0)


def test_oscillating_bad_period_raises():
    with pytest.raises(ValueError):
        oscillating_schedule(0, 10, period=0)
