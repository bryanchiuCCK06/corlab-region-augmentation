# Failure Analysis

Two concrete bugs in the prototype work, each with a fix and a regression test in this
repository. Written so the failures are not silently repeated.

---

## Failure 1 — Image-mask desynchronization

**Observed symptom.** In the CT liver-tumor prototype, the foreground and combined
geometric conditions collapsed to ~0 Dice; the ordering of results tracked how much
geometric augmentation touched the tumor.

**Scientific consequence.** Every geometric training pair was mislabeled on exactly the
pixels that matter (the tumor), so the network received gradient noise on its only
positive targets. Any conclusion drawn from those runs about "where to augment" is
invalid, because the geometry itself was corrupted.

**Root cause.** In the prototype dataset, geometric augmentation warped the image
(`map_coordinates` on the HU array) but the label mask was returned unchanged from
`__getitem__`. Image and mask therefore underwent different spatial transforms.

**Diagnosis.** Reading `CTSliceDS.__getitem__`: `hu` passes through the warp/scale
functions while `y` is built from the untouched `s.mask`. Confirmed against the project
notes (hypothesis H3).

**Fix.** `corlab_aug.transforms.paired_spatial` samples spatial parameters once
(`SpatialParams`) and resamples **both** arrays with the same coordinate map — bilinear
for the image, nearest-neighbor for the mask. Spatial transforms are applied to the whole
array and are never region-restricted. It is structurally impossible to transform one
without the other through this API.

**Regression test.** `tests/test_transform_sync.py` asserts centroid, bounding-box, and
Dice-overlap alignment between the transformed image foreground and the transported mask
across rotation, translation, scale, flip, elastic, and composed transforms, plus
mask-interpolation integrity and same-seed determinism.

**Possible effect on old experiments.** All CT-prototype geometric and combined results
are considered invalid. Intensity-only CT results are not affected by this bug (no warp),
but see Failure 2.

---

## Failure 2 — Ground-truth boundary leakage

**Observed risk.** Foreground-only and background-only augmentation defined their region
by dilating the ground-truth mask. The augmentation boundary therefore traced the label
outline.

**Scientific consequence.** A model can learn "the target is wherever the augmentation
signature stops" — a cue present during training (where the region is GT-derived) but
absent at validation/inference (where no label exists). This inflates or distorts the
foreground/background comparison and does not reflect anatomy learning.

**Mechanism.** With intensity-only augmentation on a small target, the region interior has
a different noise texture/variance than the exterior; the boundary between them coincides
with the (dilated) label edge. That boundary is an exploitable statistical flag.

**Current mitigation.**
1. `corlab_aug.region_augmentation.build_region` requires an explicit `roi` that is
   **independent of the GT mask** and raises `ValueError` if none is given — callers
   cannot silently fall back to the label.
2. A progressive augmentation schedule (`schedules.progressive_schedule`) ramps strength
   in, so the model cannot immediately key on the region early in training. (New;
   unvalidated — see below.)
3. The GT-derived region survives only as `build_leaky_region_for_diagnosis`, whose name
   marks it as a diagnostic, never a training default.

**Diagnostics.** `corlab_aug.diagnostics`:
- `region_gt_alignment(region, gt_mask)` — IoU of the region with the label; high alignment
  is the risk indicator (an independent ROI scores low).
- `boundary_leakage_score(original, augmented, region)` — ratio of boundary-band change to
  interior change; ~1 for interior-filling noise, large for a boundary-tracing artifact.

**Remaining limitation.** These diagnostics measure specific mechanisms (label overlap; a
mean boundary step). They do **not** prove the absence of an exploitable cue — a
variance/texture discontinuity at the region edge can still exist even when the mean-step
score is near 1. Honest framing: the repo *reduces and measures* this risk; it does not
certify its elimination. Empirical validation that the progressive schedule helps is still
outstanding.
