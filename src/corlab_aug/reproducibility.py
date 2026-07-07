"""Centralized seed handling and environment capture.

The prototype notebooks each defined their own ``set_seed``. This module unifies
that and is explicit about what determinism level is actually achievable, which the
notebooks were not.

Three distinct guarantees, from strongest to weakest:

- **deterministic configuration** — the same seed produces the same random draws
  within a single process/run on the same hardware and library versions.
- **best-effort reproducibility** — cuDNN deterministic flags are set when torch is
  present, but exact GPU reproducibility still depends on drivers and kernels.
- **cross-hardware bitwise reproducibility** — NOT guaranteed. Different CPUs/GPUs and
  BLAS/cuDNN versions can produce slightly different floating-point results.
"""

from __future__ import annotations

import os
import platform
import random
from dataclasses import asdict, dataclass

import numpy as np


def seed_everything(seed: int, *, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy, and (if installed) PyTorch CPU/CUDA.

    Torch is imported lazily so the core library has no hard torch dependency.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        # Best-effort determinism; see module docstring for the honest caveat.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn`` so worker RNGs are seeded reproducibly.

    Torch seeds each worker's base seed; we derive NumPy/Python seeds from it.
    """
    try:
        import torch

        base = torch.initial_seed() % 2**32
    except ImportError:
        base = worker_id
    np.random.seed(base)
    random.seed(base)


@dataclass
class ReproInfo:
    """Snapshot of the environment relevant to reproducibility."""

    seed: int | None
    python_version: str
    platform: str
    numpy_version: str
    torch_version: str | None
    cuda_version: str | None
    gpu_name: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def reproducibility_info(seed: int | None = None) -> ReproInfo:
    """Collect environment info for logging alongside an experiment."""
    torch_version = cuda_version = gpu_name = None
    try:
        import torch

        torch_version = torch.__version__
        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    return ReproInfo(
        seed=seed,
        python_version=platform.python_version(),
        platform=platform.platform(),
        numpy_version=np.__version__,
        torch_version=torch_version,
        cuda_version=cuda_version,
        gpu_name=gpu_name,
    )
