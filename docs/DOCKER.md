# Docker

A single lightweight **CPU** image for reproducible dependency install, linting, tests,
and the synthetic smoke pipeline. It intentionally omits torch/CUDA.

## Build

```bash
docker build -t corlab-aug .
```

## Run the default (lint + tests + coverage)

```bash
docker run --rm corlab-aug
```

## Run just the smoke pipeline

```bash
docker run --rm corlab-aug pytest tests/test_smoke_pipeline.py -q
```

## Interactive shell

```bash
docker run --rm -it corlab-aug bash
```

## GPU / training

No GPU Dockerfile is provided. Real training needs torch and nnU-Net, which depend on the
cluster's CUDA/driver stack; a GPU image is only worth adding once it is actually built and
verified there. Do not claim GPU validation that has not been performed. When it is added,
it should pin the torch/CUDA versions that match the cluster.

## Validation status

The commands above are the exact commands to run. Whether this image has been *built* in a
given environment is recorded in `docs/REPOSITORY_EXTRACTION_REPORT.md` — the Docker build
itself requires network/registry access that may not be available where this repo was
assembled, so its build status is reported honestly there rather than assumed.
