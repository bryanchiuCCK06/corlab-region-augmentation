# corlab-region-augmentation

Reusable, tested implementation of **region-aware data augmentation** for medical
image segmentation ablations, extracted from the CorLab (UPenn) prototype notebooks.

> **Status: private, unpublished research.** Do not push to a public remote or share
> outside the lab without supervisor (Cameron) approval. See "Publication status".

## Research question

Does applying data augmentation only to specific spatial regions of a medical image
outperform whole-image augmentation? The ablation compares four conditions:

| Arm | Condition | What is augmented |
|---|---|---|
| A | `baseline` (none) | nothing (control) |
| B | `whole_image` | the whole image |
| C | `foreground` | intensity restricted to a foreground ROI |
| D | `background` | intensity restricted to the background |

Two rules make the comparison valid, and are enforced structurally by this library
(see `docs/FAILURE_ANALYSIS.md`):

1. **Spatial transforms are paired** — sampled once, applied to image and mask together,
   and never region-restricted.
2. **The augmentation region is derived independently of the ground-truth mask**, so the
   augmentation boundary cannot act as a proxy for the label.

## Repository structure

```
configs/       four YAML condition files (A/B/C/D)
src/corlab_aug/ reusable library (transforms, region aug, schedules, config, metrics, ...)
tests/         synthetic CPU-only pytest suite
notebooks/     two clean notebooks that import from src (no private data)
docs/          architecture, failure analysis, experiment history, privacy, extraction report
```

## Setup

```bash
python -m pip install -e ".[dev]"        # core + test tooling (no torch needed)
python -m pip install -e ".[dev,train]"  # add torch + SimpleITK to actually train
```

## Run the tests

```bash
pytest                      # full synthetic suite, CPU only
pytest --cov                # with coverage
```

None of the core tests need private data, Google Drive, W&B, a GPU, or the cluster.

## Synthetic smoke pipeline

The smoke test drives the whole data path on synthetic arrays:

```bash
pytest tests/test_smoke_pipeline.py -q
```

## Example configuration

```yaml
# configs/foreground.yaml (excerpt)
region_mode: foreground
intensity: { enabled: true, sigma: 25.0, match_energy: false, dilation_px: 5 }
spatial:   { enabled: true, max_rotation_deg: 15.0, scale_range: [0.9, 1.1] }
schedule:  { kind: progressive, min_strength: 0.0, max_strength: 1.0, warmup_frac: 0.1 }
```

Load and validate a config:

```python
from corlab_aug import load_config
cfg = load_config("configs/foreground.yaml")  # raises ConfigError on invalid settings
```

## Notebooks

- `notebooks/01_geometry_diagnosis.ipynb` — is the target separable? demonstrates the
  boundary-leakage risk. Runs on synthetic data.
- `notebooks/02_results_analysis.ipynb` — renders the A/B/C/D comparison from an
  aggregate metrics CSV (synthetic placeholder included so it runs out of the box).

Both import all logic from `src/`; they reimplement nothing.

## Private-data requirements

The reusable library and all tests run without any private data. To reproduce a real
training run you additionally need, outside this repo:

- a CT dataset in NIfTI form (e.g. AbdomenCT-1K / WAW-TACE) on the cluster;
- an **independent** foreground ROI per slice (e.g. a coarse liver window or a separate
  organ segmentation) — *not* the tumor label;
- the torch / nnU-Net training stack (`.[train]`).

Data paths and credentials are supplied via environment/config outside version control.
See `docs/PRIVACY_AND_DATA_HANDLING.md`.

## Known limitations

- The **schedules** (fixed/oscillating/progressive) are newly implemented from the
  meeting notes and are **not yet empirically validated** as a leakage mitigation.
- The boundary-leakage diagnostic measures one mechanism (a mean boundary step); it
  cannot prove the absence of all exploitable cues.
- The independent-ROI source (intensity window vs. provided organ mask vs. random) is an
  open research choice, left configurable.
- 2D-slice logic only; the 3D nnU-Net integration is future work.

## Publication status

Unpublished. Public release requires supervisor approval. Before any public push:
review `docs/PRIVACY_AND_DATA_HANDLING.md`, confirm no patient data or credentials are in
history, and resolve the items in `docs/REPOSITORY_EXTRACTION_REPORT.md`
("items requiring supervisor approval").
