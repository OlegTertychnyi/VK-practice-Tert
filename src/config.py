"""Project-wide configuration and path helpers."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIGS_DIR = PROJECT_ROOT / "configs"

for _d in (DATA_DIR, ARTIFACTS_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load YAML config; defaults to configs/default.yaml."""
    cfg_path = Path(path) if path is not None else CONFIGS_DIR / "default.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class Paths:
    """Resolved local paths for a given subset."""
    subset: str
    local_dir: Path

    @property
    def root(self) -> Path:
        return self.local_dir

    @property
    def subsample_dir(self) -> Path:
        return self.local_dir / "subsamples" / self.subset

    @property
    def train_dir(self) -> Path:
        return self.subsample_dir / "train"

    @property
    def val_dir(self) -> Path:
        return self.subsample_dir / "validation"

    @property
    def metadata_dir(self) -> Path:
        return self.local_dir / "metadata"

    @property
    def users_meta(self) -> Path:
        return self.metadata_dir / "users_metadata.parquet"

    @property
    def items_meta(self) -> Path:
        return self.metadata_dir / "items_metadata.parquet"

    @property
    def item_embeddings(self) -> Path:
        return self.metadata_dir / "item_embeddings.npz"

    @property
    def cache_dir(self) -> Path:
        d = ARTIFACTS_DIR / self.subset
        d.mkdir(parents=True, exist_ok=True)
        return d


def make_paths(subset: str, local_dir: str | os.PathLike[str] | None = None) -> Paths:
    base = Path(local_dir) if local_dir is not None else DATA_DIR / "VK-LSVD"
    return Paths(subset=subset, local_dir=base)
