# Repository Extraction Report

## 1. Source files reviewed

- `ct_liver_augmentation_prototype_v5__2_.ipynb` (WAW-TACE CT liver-tumor prototype) —
  inspected in full (27 code cells).
- `region_aug_prototype_fixed.ipynb` (retinal fundus prototype; "fixed" refers to an
  internal fundus fix, not the desync/leakage fixes) — inspected in full (26 code cells).
- `Medical_Research_CorLab.txt` (lab README + running log).
- `AbdomenCT1K_Liver_Trial__1_.ipynb` — **referenced but not delivered**; could not be
  inspected. Recorded in the manifest and SOURCE_INVENTORY.md.

## 2. Selected authoritative implementations

See CURRENT_PIPELINE.md. Summary: paired spatial transforms (new), GT-independent region
construction (new), per-pixel intensity default with matched-energy option (from CT + fundus),
group-level split (both notebooks), schedules (new), Dice metric (both notebooks).

## 3. Rejected / obsolete versions

- CT v5 `_apply_warp_in_region` + untouched mask → replaced by `paired_spatial`.
- CT v5 `_region_masks(tumor_mask)` (GT-derived region) → demoted to a diagnostic-only helper.
- Fundus full pipeline → superseded; only the diagnostic, split, matched-energy idea kept.

## 4. Ambiguities

- Best independent-ROI source for the foreground arm (intensity window vs. supplied organ
  mask vs. random) — left configurable; unresolved.
- Whether the progressive schedule mitigates leakage in practice — unvalidated.
- The un-delivered AbdomenCT-1K trial notebook may contain newer data-loading logic that
  should be reconciled when available.

## 5. Files archived / excluded

- Output-stripped copies of both notebooks in `archive/notebooks_original/` (gitignored).
  Originals were 4.01 MB and 2.97 MB (embedded patient imagery); stripped to ~87 KB / ~78 KB.
- Lab README copied to `archive/notes_original/`.
- Manifest at `archive/manifests/SOURCE_MANIFEST.md` (includes original SHA-256 hashes).
- Excluded entirely: all patient images, NIfTI volumes, real masks, Drive paths, credentials.

## 6. Repository structure created

`configs/` (4 YAML), `src/corlab_aug/` (9 modules), `tests/` (7 files + conftest),
`notebooks/` (2 clean), `docs/` (11 documents), `.github/workflows/tests.yml`, `Dockerfile`,
`pyproject.toml`, `.gitignore`, `README.md`.

## 7. Code extracted (modules)

`config.py`, `transforms.py`, `region_augmentation.py`, `schedules.py`, `reproducibility.py`,
`diagnostics.py`, `metrics.py`, `experiment_metadata.py`, `__init__.py`.

## 8. Tests added

`test_transform_sync.py`, `test_mask_integrity.py`, `test_region_augmentation.py`,
`test_schedules.py`, `test_config.py`, `test_repro_meta_diag.py`, `test_smoke_pipeline.py`,
plus `conftest.py`.

## 9. Commands run

```
pip install -e ".[dev]"
pytest --cov
ruff check .
python (execute notebooks/01_geometry_diagnosis.ipynb code)
git init / add / commit   (local only)
```

## 10. Actual verified results

- **Tests: 86 passed, 1 skipped** (the skipped one is the optional torch step; torch is not
  installed in this environment). Verified by running `pytest`.
- **Coverage: 90%** overall (transforms 96%, schedules 100%, region 92%, config 92%).
- **Lint: `ruff check .` → "All checks passed!"** on `src/` and `tests/` (notebooks excluded
  from lint by config).
- **Notebook 01 executes cleanly** end-to-end on synthetic data (verified by executing its
  code cells): compact target mix16 = 0.25 vs. interleaved = 1.00; independent-ROI GT
  alignment 0.147 vs. GT-derived 0.416; additive-noise leakage score ≈ 0.94.

## 11. CI validation status

`.github/workflows/tests.yml` is configured (lint + tests + coverage on Python 3.10–3.12).
It has **not** been run remotely, because no Git remote exists (per instructions). No
build-status badge is claimed.

## 12. Docker validation status

`Dockerfile` (CPU) and `docs/DOCKER.md` are written. The image was **not built**: no Docker
daemon is available in the environment where this repo was assembled. Build/run commands are
documented but their success is **not** asserted. No GPU Dockerfile is provided (no GPU
validation was performed).

## 13. Privacy findings

Automated scan of the tracked tree (excluding gitignored `archive/`) found: no Google
Drive/Colab paths, no credentials/tokens, no absolute local paths, and no files > 500 KB.
Generated notebooks contain no outputs and no embedded data. `archive/` is gitignored.

## 14. Scientific behavior changes vs. the notebooks

1. Augmentation region no longer traces the GT mask by default (now requires an independent ROI).
2. Spatial augmentation is paired and never region-restricted (fixes the desync bug).
3. Fixed/oscillating/progressive schedules are newly introduced.

## 15. Unresolved risks

- Progressive schedule as a leakage mitigation is unproven.
- Boundary-leakage diagnostics measure specific mechanisms, not all possible cues.
- Historical CT v5 geometric/foreground/background results are invalid/confounded and must
  not be cited (see EXPERIMENT_HISTORY.md).
- The AbdomenCT-1K trial notebook was not available for reconciliation.

## 16. Recommended next actions

1. Wire `corlab_aug` into the nnU-Net trainer; supply an independent liver ROI per case.
2. Re-run A/B/C/D with multiple seeds, logging Dice + the leakage diagnostics.
3. Design an experiment that actually tests whether the progressive schedule reduces leakage.
4. When the AbdomenCT-1K notebook is available, inventory it and reconcile the data loaders.
5. Build and run the Docker image on a real host to confirm the environment.

## 17. Items requiring supervisor approval before publication

- The three scientific behavior changes in §14 (especially the GT-independent region), which
  change how the ablation is defined relative to prior runs.
- The invalidation of historical CT v5 geometric/foreground/background results.
- Any public release (confirm privacy items in PRIVACY_AND_DATA_HANDLING.md first).
