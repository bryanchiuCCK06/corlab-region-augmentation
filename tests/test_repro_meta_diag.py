"""Tests for reproducibility, experiment metadata, and diagnostics helpers."""

from __future__ import annotations

import json

import numpy as np

from corlab_aug.config import ExperimentConfig
from corlab_aug.diagnostics import (
    boundary_leakage_score,
    patch_mix_fraction,
    region_boundary,
    region_gt_alignment,
)
from corlab_aug.experiment_metadata import collect_metadata
from corlab_aug.reproducibility import reproducibility_info, seed_everything, seed_worker


def test_seed_everything_is_reproducible():
    seed_everything(123)
    a = np.random.rand(5)
    seed_everything(123)
    b = np.random.rand(5)
    assert np.array_equal(a, b)


def test_seed_worker_runs():
    seed_worker(0)  # must not raise without torch
    x = np.random.rand(3)
    assert x.shape == (3,)


def test_reproducibility_info_fields():
    info = reproducibility_info(seed=7).to_dict()
    assert info["seed"] == 7
    assert info["numpy_version"] == np.__version__
    assert "python_version" in info and "platform" in info


def test_collect_metadata_and_save(tmp_path):
    cfg = ExperimentConfig(region_mode="none").validate()
    meta = collect_metadata(cfg)
    d = meta.to_dict()
    assert d["config"]["region_mode"] == "none"
    assert "reproducibility" in d and "git" in d
    out = tmp_path / "meta" / "run.json"
    meta.save(out)
    assert out.exists()
    loaded = json.loads(out.read_text())
    assert loaded["config"]["seed"] == 0


def test_patch_mix_fraction_compact_is_low():
    # A single compact block: few tiles contain both fg and bg -> low mix.
    m = np.zeros((64, 64), np.uint8)
    m[24:40, 24:40] = 1
    compact = patch_mix_fraction(m, 16)
    # A checkerboard-like interleaving -> high mix.
    inter = np.indices((64, 64)).sum(axis=0) % 2
    interleaved = patch_mix_fraction(inter.astype(np.uint8), 16)
    assert compact < interleaved


def test_region_boundary_is_thin():
    r = np.zeros((32, 32), np.uint8)
    r[8:24, 8:24] = 1
    b = region_boundary(r)
    assert b.sum() < r.sum()  # boundary is a subset
    assert b.sum() > 0


def test_boundary_leakage_score_high_for_rim_only_change():
    # A perturbation applied ONLY at the region rim should score high.
    img = np.zeros((32, 32), np.float32)
    r = np.zeros((32, 32), np.uint8)
    r[8:24, 8:24] = 1
    rim = region_boundary(r)
    aug = img.copy()
    aug[rim == 1] = 1.0
    score = boundary_leakage_score(img, aug, r)
    # Interior untouched, boundary changed -> maximal leakage signal.
    assert score > 1.5  # np.inf satisfies this


def test_region_gt_alignment_bounds():
    a = np.zeros((16, 16), np.uint8)
    a[:8, :8] = 1
    assert region_gt_alignment(a, a) == 1.0
    b = np.zeros((16, 16), np.uint8)
    b[8:, 8:] = 1
    assert region_gt_alignment(a, b) == 0.0
