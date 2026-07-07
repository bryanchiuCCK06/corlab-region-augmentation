# Testing

All tests are synthetic and CPU-only. None require private data, Google Drive, W&B, a
GPU, or the cluster.

```bash
pytest              # run everything
pytest --cov        # with coverage
pytest tests/test_transform_sync.py   # one file
```

## What each suite covers

| File | Focus |
|---|---|
| `test_transform_sync.py` | image-mask alignment (centroid, bbox, Dice, elastic, composed, determinism, mask interpolation) — the Failure 1 regression |
| `test_mask_integrity.py` | binary/multiclass labels stay valid; no fractional labels/NaNs; empty/full/tiny/border masks; dtypes |
| `test_region_augmentation.py` | region restriction correctness; GT-independence (raises without ROI); leakage diagnostics; matched-energy vs per-pixel — the Failure 2 guards |
| `test_schedules.py` | fixed/oscillating/progressive at endpoints, monotonicity, periodicity, bounds, invalid params |
| `test_config.py` | all four shipped configs validate; invalid configs raise clear `ConfigError`s |
| `test_repro_meta_diag.py` | seeding reproducibility, metadata capture/save, diagnostic helpers |
| `test_smoke_pipeline.py` | end-to-end synthetic data path; optional torch step via `importorskip` |

## Conventions

- Fixtures (synthetic image/mask/ROI) live in `conftest.py`.
- The torch-dependent test is skipped automatically when torch is absent, so the suite is
  green in a torch-free environment (including CI by default).
- A test that fails must not be silenced; it indicates either a real regression or a wrong
  expectation. The boundary-leakage metric, for example, was corrected because a test
  exposed that the original definition returned 1.0 for a rim-only change.
