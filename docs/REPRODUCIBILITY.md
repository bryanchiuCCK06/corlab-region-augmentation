# Reproducibility

`corlab_aug.reproducibility` centralizes seeding and environment capture. It is explicit
about three different guarantees, which the prototype notebooks conflated.

## Three levels

1. **Deterministic configuration.** `seed_everything(seed)` seeds Python, NumPy, and (if
   installed) PyTorch CPU/CUDA, and sets `PYTHONHASHSEED`. On the same machine and library
   versions, the same seed reproduces the same random draws within a run.

2. **Best-effort reproducibility.** When torch is present, cuDNN is set to
   `deterministic=True`, `benchmark=False`. Exact GPU reproducibility still depends on
   drivers, kernels, and non-deterministic ops.

3. **Cross-hardware bitwise reproducibility.** *Not guaranteed.* Different CPUs/GPUs and
   BLAS/cuDNN versions can produce slightly different floating-point results.

## Dataloader workers

Use `seed_worker` as `DataLoader(worker_init_fn=seed_worker)` so each worker's NumPy/Python
RNG is seeded from torch's per-worker base seed. Augmentation RNGs passed explicitly
(`np.random.RandomState(seed)`) are the recommended pattern for the transforms in this
library, because they make each augmentation call independently reproducible.

## Recording provenance

`experiment_metadata.collect_metadata(cfg)` captures, for a run:

- the full validated config and seed;
- Python / NumPy / (torch, CUDA, GPU) versions;
- Git commit and a dirty-working-tree flag;
- a UTC timestamp.

`meta.save(path)` writes it as JSON next to the run outputs. W&B is optional and never
required — the same dict can be handed to any tracker.

## Practical recipe

```python
from corlab_aug import load_config
from corlab_aug.reproducibility import seed_everything
from corlab_aug.experiment_metadata import collect_metadata

cfg = load_config("configs/foreground.yaml")
seed_everything(cfg.seed)
collect_metadata(cfg).save("runs/foreground/metadata.json")
# ... train ...
```
