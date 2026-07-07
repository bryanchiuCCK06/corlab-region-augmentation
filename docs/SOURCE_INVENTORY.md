# Source Inventory

Inventory of every source artifact reviewed during extraction. "Verified" means the
behavior was read directly from the cell source. Nothing here was inferred from
filenames alone.

## Files reviewed

### 1. `ct_liver_augmentation_prototype_v5__2_.ipynb`

- **Type:** Colab notebook (49 cells: 27 code, 22 markdown).
- **Purpose:** 2D region-aware augmentation ablation on **WAW-TACE** HCC liver-tumor CT.
- **Experiment type:** Attention U-Net, single-channel 2D axial slices (256×256),
  Tversky+BCE loss tuned for ~1% tumor coverage, patient-level split, tumor-only Dice.
- **Dataset assumptions:** WAW-TACE arterial phase (phase 1); multi-organ label files
  merged to a binary tumor mask; raw HU kept until after augmentation.
- **Augmentation modes:** `intensity` (per-pixel HU Gaussian noise, σ=25),
  `geometric` (region-restricted elastic warp + local scale), `both`.
- **Region construction:** foreground = `dilate_2d(tumor_mask, 5)`; background = its
  complement; whole = ones. **Region is derived from the ground-truth mask.**
- **Schedule implementation:** none (fixed augmentation every epoch).
- **Output artifacts:** `q1_dice_hd95_results.csv`, `q3a_single_aug_all_modes.png`,
  prediction/error-map figures.
- **Hard-coded paths:** `/content/drive/MyDrive/CorLab/ct_scan_liver/...` throughout.
- **Privacy concerns:** embedded CT slice images in outputs; Google Drive paths.
- **Key functions:** `find_ct_scan`, `find_tumor_masks`, `load_nifti_volume`,
  `load_and_merge_masks`, `extract_slices`, `hu_to_display`, `dilate_2d`,
  `patch_mix_fraction`, `_region_masks`, `_add_hu_noise`, `_apply_warp_in_region`,
  `_scale_in_region`, `_geometric`, `_augment_region`, `apply_{whole,foreground,background}_noise`,
  `CTSliceDS`, `split_by_patient`, `AttentionUNet`, `tversky_loss`, `TverskyBCE`,
  `binary_metrics`, `train_one`.
- **Status:** Most recent and most scientifically relevant prototype, but contains
  **two known bugs** (see SOURCE_DECISION_LOG.md and FAILURE_ANALYSIS.md).
- **Disposition:** convert reusable logic into modules (with corrections); archive
  the notebook; do not retain verbatim.

### 2. `region_aug_prototype_fixed.ipynb`  → archived as `..._FUNDUS.ipynb`

- **Type:** Colab notebook (49 cells: 26 code, 23 markdown).
- **Purpose:** 2D region-aware augmentation prototype on **retinal fundus** vessel
  segmentation. This is the **earliest** experiment, later abandoned.
- **Experiment type:** plain U-Net (RGB 3-channel), BCE+Dice, subject-level split,
  full-image Dice, threshold sweep, held-out corruptions (blur, gamma).
- **Dataset assumptions:** LabelMe-style fundus folders indexed via `data summary.xlsx`;
  `003` and `003-1` collapsed to one `subject_id` to prevent leakage.
- **Augmentation modes:** `intensity` only — additive Gaussian noise with
  **matched total energy** (`σ_region = σ·sqrt(N_fov/N_region)`, capped at 0.6). No
  geometric augmentation.
- **Region construction:** foreground = `dilate(vessel_mask, 3)`; background =
  `fov & ~fg`. **Region is derived from the ground-truth mask.**
- **Schedule implementation:** none.
- **Output artifacts:** `results_best_dice_sweep.csv`, `results_pred_pos_rate.csv`, figures.
- **Hard-coded paths:** `/content/drive/MyDrive/CorLab/Retinal Fundus/...`.
- **Privacy concerns:** embedded fundus images and base64 `imageData` in JSON/outputs.
- **Key functions:** `build_dataset_index`, `get_subject_id_from_subfolder`,
  `load_raw_image`, `load_mask`, `make_fov_mask`, `dilate`, `patch_mix_fraction`,
  `run_diagnostic`, `_region_sigma`, `add_noise_in_region`,
  `apply_{whole_image,foreground,background}_noise`, `VesselDS`, `split_bases`,
  `UNet`, `dice_loss`, `BCEDice`, `binary_metrics`, `cl_dice`, `train_one`.
- **Status:** superseded test bed; useful mainly for the **matched-energy** idea, the
  **subject-level split**, the **patch-mixing diagnostic**, and the held-out corruptions.
- **Disposition:** archive; extract only the diagnostic, split, and corruption ideas.

### 3. `Medical_Research_CorLab.txt` (project README + running log)

- **Type:** plain-text lab log.
- **Purpose:** experiment history, June 23 results, supervisor meeting decisions, and
  the failure hypotheses (H1 leakage, H2 empty-prediction basin, H3 desync).
- **Disposition:** primary evidence for EXPERIMENT_HISTORY.md and FAILURE_ANALYSIS.md.

### 4. `AbdomenCT1K_Liver_Trial__1_.ipynb` — **referenced but not supplied**

- Listed in the session's upload manifest and described in project notes as the current
  direction (liver segmentation on AbdomenCT-1K with nnU-Net v2), but the file itself
  was not delivered to the workspace and could not be inspected.
- **Disposition:** excluded. No code extracted. Recorded in the manifest. When it is
  available it should be inventoried and, if it supersedes the v5 dataset logic, folded
  into `data/` loaders following the same corrected-augmentation contract used here.

## Cross-cutting observations

- Both notebooks independently converged on: region-aware intensity augmentation,
  a patch-mixing geometry diagnostic, patient/subject-level splitting, and held-out
  corruption evaluation. These are the reusable, cross-validated ideas.
- Both notebooks **derive the augmentation region from the GT mask**, which is the
  boundary-leakage risk the project later flagged. The clean repo deliberately breaks
  this coupling (see CURRENT_PIPELINE.md).
- Only the CT notebook has geometric augmentation, and it is where the
  image/mask desynchronization bug lives.
