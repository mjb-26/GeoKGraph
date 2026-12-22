"""Shared utilities for the GeoKGraph RQ5 ablation study."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(name: str) -> Dict[str, Any]:
    """Load a YAML config from configs/."""
    path = REPO_ROOT / "configs" / f"{name}.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def global_config() -> Dict[str, Any]:
    return load_config("global")


def ablation_config(name: str) -> Dict[str, Any]:
    """Load a config from configs/ablations/."""
    path = REPO_ROOT / "configs" / "ablations" / f"{name}.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cascade_artifacts() -> Dict[str, Dict[str, Any]]:
    """Return the local artifact map for each cascade condition."""
    return global_config()["cascade_artifacts"]


def upstream_config() -> Dict[str, Any]:
    """Return the sibling-RQ artifact paths used to stage RQ5 inputs."""
    return global_config()["upstream"]


def resolve_repo_path(relative: str) -> Path:
    """Resolve a path relative to the RQ5 root."""
    p = Path(relative)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def ensure_dir(path: Path | str) -> Path:
    """Ensure a directory exists and return its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def result_path(*parts: str) -> Path:
    """Return a path under results/ and ensure the parent directory exists."""
    p = REPO_ROOT / "results" / Path(*parts)
    ensure_dir(p.parent)
    return p


def data_path(*parts: str) -> Path:
    """Return a path under data/."""
    return REPO_ROOT / "data" / Path(*parts)


def set_seed(seed: int | None = None) -> np.random.Generator:
    """Set global seeds and return a numpy Generator."""
    if seed is None:
        seed = global_config().get("project", {}).get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def write_jsonl(path: Path | str, records: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def config_hash(config: Dict[str, Any]) -> str:
    """Stable hash for a config dict."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]
