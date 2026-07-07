# Architecture

Data flow for one experiment condition:

```
YAML config
  -> load_config() + ExperimentConfig.validate()   (config.py)
  -> seed_everything(seed)                          (reproducibility.py)
  -> per batch, per epoch:
       strength = <schedule>(epoch, total_epochs)   (schedules.py)
       params   = sample_spatial_params(...)        (transforms.py)
       img, msk = paired_spatial(img, msk, params)  (transforms.py)  # image+mask together
       region   = build_region(mode, shape, roi=<independent ROI>)   (region_augmentation.py)
       img      = region_intensity_augment(img, region, rng,
                                           sigma = base_sigma * strength)
  -> training step (torch / nnU-Net, outside this library)
  -> dice_score(pred, target)                       (metrics.py)
  -> collect_metadata(cfg).save(...)                (experiment_metadata.py)
```

## Module responsibilities

| Module | Responsibility | Depends on |
|---|---|---|
| `config.py` | typed config, YAML load, validation | pyyaml |
| `reproducibility.py` | seeding, env capture; torch optional | numpy |
| `transforms.py` | **paired** spatial transforms (whole-image) | numpy, scipy |
| `region_augmentation.py` | region construction (GT-independent) + region-restricted intensity | numpy, scipy |
| `schedules.py` | augmentation-strength-over-epoch curves | (stdlib) |
| `diagnostics.py` | separability + leakage measurements | numpy, scipy |
| `metrics.py` | Dice / confusion counts | numpy |
| `experiment_metadata.py` | provenance record (config+seed+git+env) | config, reproducibility |

## Design invariants (enforced by tests)

1. Spatial transforms act on the whole array and always move image and mask identically.
2. Region restriction applies to **intensity** only.
3. A restricted region requires an ROI **independent of the GT mask**; otherwise it raises.
4. Intensity augmentation never mutates the mask.
5. Group-level (patient/subject) splitting only.

## Boundaries (intentionally out of scope)

- Model definition, loss selection, and the training loop live with the trainer
  (torch / nnU-Net), not in this library. The library provides data transforms, config,
  schedules, metrics, and diagnostics — the pieces that were buggy or duplicated across
  notebooks and benefit most from tests.
