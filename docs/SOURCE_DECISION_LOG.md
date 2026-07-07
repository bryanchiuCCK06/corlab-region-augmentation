# Source Decision Log

For each place where the two notebooks conflict (or where a notebook conflicts with
the project's own later conclusions), this records the evidence and the chosen
implementation. "Chosen" always means the scientifically safest reversible option.

---

## D1 — Region derivation: from the GT mask vs. independent of it

- **Files:** both notebooks.
- **What they do:** both build the foreground region by dilating the ground-truth
  segmentation mask (`dilate_2d(tumor_mask, 5)` in CT; `dilate(vessel_mask, 3)` in fundus).
- **Problem:** the project notes (H1) and the meeting log identify this as
  *augmentation-support leakage* — the augmented region traces the label boundary, so a
  model can learn "the label is wherever the augmentation signature is." That cue is
  absent at validation time, which the notes tie to the C/D collapse.
- **Evidence used:** README hypotheses H1; the CT notebook's own comment that
  intensity-only augmentation lets the model "learn a find-the-noisy-patch shortcut."
- **Decision:** In the clean repo the augmentation region is **derived independently of
  the GT mask** (`region_augmentation.build_region`), from a supplied ROI / anatomical
  window / random support. The GT-derived path is retained only as an explicitly named,
  documented *diagnostic* used to demonstrate the leakage, never as a training default.
- **Uncertainty:** which independent region source is best (intensity window vs.
  provided liver ROI vs. random) is an open research question; the module accepts a
  region provider so this can be swapped without touching training.
- **Requires supervisor review:** yes — this is a scientific behavior change, flagged in
  the extraction report.

## D2 — Intensity scaling: matched *energy* vs. matched *per-pixel* sigma

- **Files:** fundus (matched energy) vs. CT v5 (matched per-pixel).
- **Fundus:** `σ_region = σ·sqrt(N_fov/N_region)`, capped at 0.6.
- **CT v5:** identical per-pixel σ (25 HU) across whole/fg/bg, explicitly rejecting
  matched energy because for a ~1% target it forced foreground σ to ~150 HU and erased
  the tumor.
- **Decision:** default to **per-pixel matching** for low-coverage foregrounds (the CT
  conclusion), but keep matched-energy available as a selectable mode, since it is the
  right fairness control when regions are comparable in size. Both are implemented and
  tested; the config selects one.
- **Evidence:** the CT notebook's design comment and the README note that per-pixel
  matching is appropriate given low foreground coverage.
- **Requires review:** no — both modes preserved, default justified in docs.

## D3 — Spatial (geometric) augmentation: desynchronized vs. paired

- **File:** CT v5 only.
- **What it does:** `_apply_warp_in_region` / `_scale_in_region` warp the image (`hu`)
  inside a region, but `CTSliceDS.__getitem__` returns the **original mask untouched**.
- **Problem (H3):** every geometric training pair is misaligned on exactly the positive
  pixels that matter, producing near-zero foreground Dice.
- **Decision:** spatial transforms in the clean repo are **paired** — parameters sampled
  once, applied to both image and mask (bilinear for image, nearest for mask), and are
  **never region-restricted**. Region restriction applies to intensity transforms only.
  This is enforced structurally by `transforms.paired_spatial` and covered by regression
  tests (`test_transform_sync.py`).
- **Evidence:** README H3 root-cause analysis; direct read of `__getitem__`.
- **Requires review:** the *fix* is unambiguous; but any historical geometric results
  from v5 must be treated as invalid (flagged in EXPERIMENT_HISTORY.md).

## D4 — Data split: patient-level vs. subject-level

- Both notebooks already split by patient/subject (CT: `split_by_patient`; fundus:
  `split_bases` collapsing `003`/`003-1`). No conflict.
- **Decision:** keep group-level splitting as the only supported mode; the smoke test
  asserts no group appears in both splits.

## D5 — Loss function

- Fundus: BCE+Dice. CT: Tversky(0.3, 0.7)+0.5·BCE for ~1% coverage.
- **Decision:** loss is a training concern, out of scope for the reusable augmentation
  library. It is documented in EXPERIMENT_HISTORY.md but not extracted as a core module;
  the smoke pipeline uses a trivial numpy objective purely to prove data flow.

## D6 — Schedules (fixed / oscillating / progressive)

- **Files:** neither notebook implements a schedule. They appear only in the meeting log
  as planned work ("start with no augmentation, then iteratively add noise per epoch, so
  the model can't learn where the noise is").
- **Decision:** implemented fresh in `schedules.py` from the documented intent, and
  clearly marked as **new code requiring future validation** rather than extracted,
  validated logic. Fully unit-tested for shape/monotonicity/periodicity.
- **Requires review:** yes — the progressive schedule is a proposed mitigation for H1,
  not yet empirically shown to work.

## Summary of scientific behavior changes vs. the notebooks

1. Augmentation region no longer traces the GT mask by default (D1).
2. Spatial augmentation is paired and never region-restricted (D3).
3. Schedules are newly introduced (D6).

All three are called out in `docs/REPOSITORY_EXTRACTION_REPORT.md` under "scientific
behavior changes" and "items requiring supervisor approval."
