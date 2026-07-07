# Current (Authoritative) Pipeline

This is the pipeline the clean repository implements. It is a *synthesis*: the correct
parts of the two prototype notebooks, with the two failure modes fixed, plus the
schedule mechanism from the meeting notes. It is not a verbatim copy of either notebook,
because neither notebook is fully correct on its own.

## Selected path, stage by stage

| Stage | Source of the chosen implementation | Notes |
|---|---|---|
| Config loading | new (`config.py`) | dataclasses + explicit validation; neither notebook had a config system, only module-level globals |
| Data prep / splitting | both notebooks (agree) | group-level split (patient/subject); enforced in smoke test |
| Image-mask spatial transforms | new (`transforms.py`), fixing CT v5 | paired, sampled once, whole-image, nearest-neighbor mask |
| Region construction | new (`region_augmentation.build_region`) | region derived from an **independent ROI**, not the GT mask |
| Foreground / background intensity aug | CT v5 design (per-pixel sigma) + fundus (matched-energy option) | per-pixel default; matched-energy selectable |
| Whole-image aug | both notebooks (agree) | `region_mode: whole` |
| Fixed / oscillating / progressive schedules | new (`schedules.py`), from meeting notes | not in either notebook |
| Metrics | both notebooks (agree) | confusion-count Dice (`metrics.py`) |
| Reproducibility | unified from both `set_seed` | `reproducibility.py`, honest about determinism levels |
| Experiment logging | new (`experiment_metadata.py`) | config + seed + git + env; W&B optional |

## Why these choices

- **Paired spatial transforms** eliminate the image/mask desynchronization that produced
  near-zero foreground Dice in CT v5 (SOURCE_DECISION_LOG D3, FAILURE_ANALYSIS Failure 1).
- **GT-independent region** removes the augmentation-boundary-as-label proxy
  (D1, FAILURE_ANALYSIS Failure 2). `build_region` raises rather than silently accepting
  the label as the ROI.
- **Per-pixel sigma default** avoids the matched-energy blow-up that erased a ~1% target
  in the earlier CT run (D2); matched-energy remains available for comparable-size regions.
- **Group-level splitting** is preserved from both notebooks and asserted in tests.

## Rejected older versions

- Fundus notebook's whole pipeline (RGB, matched-energy-only, GT-derived region): superseded;
  only its diagnostic, subject-split, and matched-energy idea were kept.
- CT v5's `_apply_warp_in_region` + untouched mask: rejected as buggy; replaced by
  `paired_spatial`.
- CT v5's `_region_masks(tumor_mask)` (GT-derived region): rejected as a training path;
  kept only as `build_leaky_region_for_diagnosis` for demonstrating leakage.

## Unresolved uncertainties

- Best independent-ROI source (intensity window vs. provided organ mask vs. random).
- Whether the progressive schedule actually prevents leakage in practice (needs an
  experiment).
- Whether any *historical* results were affected by the bugs: yes — see EXPERIMENT_HISTORY.md.
  All CT v5 geometric and foreground/background numbers should be treated as invalid.
