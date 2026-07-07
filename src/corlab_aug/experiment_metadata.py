"""Capture the provenance of a run so a result can be traced back to its inputs.

Records the config, seed, environment, and Git state. W&B is intentionally *not*
required — logging is the caller's choice; this module only assembles a plain dict
that can be written to JSON or handed to any tracker.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import ExperimentConfig
from .reproducibility import reproducibility_info


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _git_state() -> dict:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
    }


@dataclass
class ExperimentMetadata:
    timestamp_utc: str
    config: dict
    reproducibility: dict
    git: dict

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


def collect_metadata(config: ExperimentConfig) -> ExperimentMetadata:
    """Assemble a full metadata record for the given (validated) config."""
    return ExperimentMetadata(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        config=config.to_dict(),
        reproducibility=reproducibility_info(seed=config.seed).to_dict(),
        git=_git_state(),
    )
