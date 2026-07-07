# Privacy and Data Handling

This repository is designed to hold **code only**. No patient data should ever enter it or
its Git history.

## Rules

- Real medical data (CT/fundus images, NIfTI volumes, patient segmentation masks, patient
  identifiers) stays **outside** the repository, on the cluster or in Drive.
- Tests and notebooks use **synthetic arrays** generated in-process. There are no data
  files committed.
- Paths, credentials, W&B tokens, and cluster addresses are supplied via environment or
  local config that is gitignored — never hard-coded. The prototype notebooks hard-coded
  `/content/drive/MyDrive/CorLab/...` paths; those are intentionally not carried over.
- Model checkpoints and large outputs are gitignored.

## Why this matters here specifically

The original notebooks were 3–4 MB each because their outputs embedded rendered CT and
fundus **images** (and base64 `imageData` in the fundus JSON). Committing them verbatim
would have put patient imagery into Git history. During extraction the notebooks were
output-stripped (dropping them to ~80 KB) and kept only in the gitignored `archive/`,
never in the tracked tree.

## The augmentation ROI is not the label

For the foreground/background arms, the region-of-interest passed to `build_region` must be
derived independently of the ground-truth mask (e.g. a coarse liver window or a separate
organ segmentation). This is a scientific requirement (see FAILURE_ANALYSIS.md), and it also
means the training path does not depend on treating the label as an input.

## Before any public release

1. Confirm `archive/` is gitignored and absent from history.
2. Scan the tree and notebook metadata/outputs for identifiers, real paths, tokens, and
   absolute local paths.
3. Confirm no data files, checkpoints, or caches are tracked.
4. Get supervisor approval (see REPOSITORY_EXTRACTION_REPORT.md).
