# Experiment History

Summarized from the lab README/log and the two prototype notebooks. Raw per-run logs are
not reproduced. Each entry marks whether the result is considered valid.

---

## E1 — Retinal fundus, 2D U-Net, vessel segmentation

- **Purpose:** cheap first test of region-restricted vs. whole-image intensity augmentation.
- **Config:** plain U-Net (RGB), BCE+Dice, subject-level split, additive Gaussian noise
  with matched total energy; held-out blur/gamma corruptions; multi-seed.
- **Main result:** foreground noise destroyed the primary cue (thin dark vessels on bright
  background); the conditions were not cleanly separable.
- **Failure indicators:** very high patch-mix fraction (vessels interdigitated with
  background), so foreground-only and background-only augmentation hit overlapping
  receptive fields.
- **Interpretation:** the anatomy is a *weak test bed*, not a refutation of the hypothesis.
- **Validity:** valid as a negative pipeline result; motivated moving to compact targets.
- **Next step taken:** switch to compact CT liver targets.

## E2 — WAW-TACE, Attention U-Net, HCC tumor CT

- **Purpose:** region-aware ablation on a compact target with rich context.
- **Config:** Attention U-Net (base=32), Tversky(0.3, 0.7)+0.5·BCE for ~1% coverage,
  per-pixel HU noise (σ=25), region-restricted elastic warp + scale, patient-level split,
  tumor-only Dice + HD95, held-out corruptions.
- **Main result:** ordering A(none) > B(whole) > D(background) > C(foreground); C and D
  collapsed, C worst.
- **Failure indicators:** the collapse tracked how much augmentation touched the tumor.
- **Root causes:**
  - **Image-mask desynchronization** in the geometric path (FAILURE_ANALYSIS Failure 1) —
    warps the image but not the label, killing foreground/combined runs.
  - **GT-derived augmentation region** (FAILURE_ANALYSIS Failure 2) — augmentation boundary
    traces the label.
  - Additional ceiling effects: high tumor-bearing slice fraction and no liver ROI crop
    capped even the baseline Dice.
- **Interpretation:** the ablation numbers reflect bugs, not the scientific question.
- **Validity:**
  - Geometric and combined (C/D) results: **invalid** (desync bug).
  - Foreground/background intensity results: **confounded** (leakage) — not trustworthy.
  - Baseline/whole intensity: usable only as a rough ceiling, given the crop/composition caveats.
- **Next step taken:** pivot to **liver** segmentation (large contiguous target) with nnU-Net
  v2 and a corrected augmentation contract — this repository.

## E3 — Liver segmentation on AbdomenCT-1K (current direction)

- **Purpose:** the intended clean ablation: large, spatially contiguous foreground so the
  foreground/background conditions are genuinely separable.
- **Config:** planned nnU-Net v2 on AbdomenCT-1K (NIfTI), W&B tracking, YAML per-run configs,
  paired spatial transforms, GT-independent region, schedules.
- **Status:** the trial notebook referenced in the session (`AbdomenCT1K_Liver_Trial`) was
  **not supplied** to this extraction and could not be inventoried (see SOURCE_INVENTORY.md).
- **Main result:** none yet.
- **Recommended next step:** wire the corrected `corlab_aug` augmentation contract into the
  nnU-Net trainer, supply an independent liver ROI per case, run A/B/C/D with multiple seeds,
  and record the boundary-leakage diagnostics alongside Dice.

---

## Newly introduced, not yet validated

The fixed/oscillating/**progressive** schedules (`schedules.py`) come from the supervisor
meeting notes, not from a completed experiment. They are unit-tested for correctness but
have **no empirical result** showing they mitigate leakage. Treat any claim that they help
as a hypothesis to be tested, and flag it for supervisor review.
