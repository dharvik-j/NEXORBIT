"""Experiment tracking — no mystery models (brief §15, §16).

Every run writes a JSON record capturing everything needed to reproduce it:
dataset and feature versions, seed, hyperparameters, library versions, git
commit, timing, and metrics. Artifacts are named by experiment id, never
``final_model_v7_really_final.pkl``.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

RESULTS_DIR = Path(__file__).resolve().parents[3] / "outputs" / "experiments"
ARTIFACT_DIR = Path(__file__).resolve().parents[3] / "outputs" / "models"


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:                                        # noqa: BLE001
        return "unknown"


def _library_versions() -> dict[str, str]:
    import numpy
    import sgp4
    import sklearn
    return {"python": sys.version.split()[0], "numpy": numpy.__version__,
            "scikit-learn": sklearn.__version__, "sgp4": sgp4.__version__}


@dataclass
class ExperimentRecord:
    """One reproducible experiment."""

    experiment_id: str
    task: str
    model_type: str
    dataset_version: str
    feature_version: str
    split_kind: str
    seed: Optional[int]
    hyperparameters: dict[str, Any]
    metrics: dict[str, Any]
    n_train: int
    n_test: int
    train_seconds: float
    inference_seconds: float
    notes: str = ""
    artifact: Optional[str] = None
    git_commit: str = field(default_factory=_git_commit)
    libraries: dict[str, str] = field(default_factory=_library_versions)
    platform: str = field(default_factory=lambda: platform.platform())
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def save(self, results_dir: Path = RESULTS_DIR) -> Path:
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / f"{self.experiment_id}.json"
        path.write_text(json.dumps(asdict(self), indent=2, default=str))
        return path


def experiment_id(task: str, model: str, split: str, seed: Optional[int]) -> str:
    """Deterministic, human-readable id. Same inputs overwrite, never accumulate."""
    return f"{task}__{model}__{split}__seed{seed if seed is not None else 'na'}"


def load_all(results_dir: Path = RESULTS_DIR) -> list[dict]:
    if not results_dir.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(results_dir.glob("*.json"))]
