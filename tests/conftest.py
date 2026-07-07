"""Shared synthetic fixtures. No real medical data, no GPU, no network."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.RandomState(0)


@pytest.fixture
def square_image():
    """64x64 image with a bright square; float32 in [0, 1]."""
    img = np.zeros((64, 64), dtype=np.float32)
    img[20:36, 40:52] = 1.0
    return img


@pytest.fixture
def square_mask(square_image):
    """Binary mask marking exactly the bright square."""
    return (square_image > 0.5).astype(np.uint8)


@pytest.fixture
def roi_independent():
    """A foreground ROI that does NOT trace the label square.

    Represents an anatomical ROI (e.g. a coarse organ window) built independently of
    the GT mask. Overlaps the square only partially.
    """
    roi = np.zeros((64, 64), dtype=np.uint8)
    roi[16:48, 32:56] = 1
    return roi


@pytest.fixture
def border_mask():
    """Mask with a foreground object touching the image border."""
    m = np.zeros((48, 48), dtype=np.uint8)
    m[0:10, 0:10] = 1
    return m


@pytest.fixture
def multiclass_mask():
    """A mask with several integer class IDs (0..3)."""
    m = np.zeros((40, 40), dtype=np.uint8)
    m[5:15, 5:15] = 1
    m[20:30, 20:30] = 2
    m[5:15, 25:35] = 3
    return m
