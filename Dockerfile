# Lightweight CPU image for installing deps, running tests, and the synthetic smoke
# pipeline. It deliberately does NOT include torch/CUDA — the core library and its tests
# do not need them. A GPU training image is a separate concern (see docs) and is not
# provided here, to avoid implying GPU validation that was not performed.
FROM python:3.12-slim

WORKDIR /app

# scipy needs a C/Fortran toolchain to build wheels on some platforms.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY configs ./configs

RUN python -m pip install --upgrade pip \
    && python -m pip install -e ".[dev]"

# Default: run lint + tests. Override to run the smoke pipeline only:
#   docker run --rm IMAGE pytest tests/test_smoke_pipeline.py -q
CMD ["sh", "-c", "ruff check . && pytest --cov"]
