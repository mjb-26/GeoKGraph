"""Shared utilities for the GeoKGraph experiment suite."""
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


def instance_methods() -> Dict[str, Dict[str, Any]]:
    """Return the ordered canonical instance method registry."""
    return global_config()["instance_methods"]


def main_table_methods() -> Dict[str, Dict[str, Any]]:
    """Registry rows that belong in tab:instance_graph."""
    return {
        key: spec
        for key, spec in instance_methods().items()
        if spec.get("in_main_table", True)
    }


def method_key_from_filename(filename: str) -> str | None:
    """Resolve a canonical method key from its configured prediction filename."""
    for method, spec in instance_methods().items():
        if spec["prediction_file"] == filename:
            return method
    return None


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


def file_sha256(path: Path | str) -> str:
    """Compute the SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash(config: Dict[str, Any]) -> str:
    """Stable hash for a config dict."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]



def dcg(scores: np.ndarray) -> float:
    """Compute DCG for a single ranked list of relevance scores."""
    if scores.size == 0:
        return 0.0
    positions = np.arange(1, scores.size + 1)
    return float(np.sum((2 ** scores - 1) / np.log2(positions + 1)))


def ideal_dcg(scores: np.ndarray, k: int) -> float:
    """Ideal DCG at k given all relevance scores for a query."""
    ideal = np.sort(scores)[::-1][:k]
    return dcg(ideal)


def compute_mrr(relevances: List[np.ndarray], threshold: int = 1) -> float:
    """Mean reciprocal rank across queries."""
    rr = []
    for rel in relevances:
        ranks = np.where(rel >= threshold)[0]
        if ranks.size > 0:
            rr.append(1.0 / (ranks[0] + 1))
        else:
            rr.append(0.0)
    return float(np.mean(rr))
