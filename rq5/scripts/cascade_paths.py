"""Condition-local asset trees for the lean RQ5 cascade."""
from __future__ import annotations

import hashlib
from pathlib import Path

from scripts.utils import REPO_ROOT, global_config

DOMAINS = ("D1", "D2", "D3")
CLEAN_FILES = (
    "chunks_{d}.jsonl",
    "embeddings_{d}.parquet",
    "ontology_{d}.json",
    "universal_triples_{d}.jsonl",
    "triple_embeddings_{d}.parquet",
)


def rq4_processed() -> Path:
    return (REPO_ROOT / global_config()["paths"]["rq4_processed"]).resolve()


def rq4_gold() -> Path:
    return (REPO_ROOT / global_config()["paths"]["rq4_gold"]).resolve()


def rq4_results() -> Path:
    return (REPO_ROOT / global_config()["paths"]["rq4_results"]).resolve()


def cascade_root() -> Path:
    return REPO_ROOT / "data" / "processed" / "cascade"


def condition_dir(condition: str, domain: str) -> Path:
    if condition == "clean":
        return rq4_processed() / domain
    return cascade_root() / condition / domain


def condition_asset_root(condition: str) -> Path:
    if condition == "clean":
        return rq4_processed()
    return cascade_root() / condition


def prediction_path(domain: str, condition: str, tag: str = "cascade") -> Path:
    p = REPO_ROOT / "results" / "runs" / f"{domain}_{condition}_{tag}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha16(path: Path) -> str:
    return file_sha256(path)[:16]


def safe_symlink(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
    dest.symlink_to(src.resolve())


def link_clean_files(dest_dir: Path, domain: str, skip: set[str] | None = None) -> None:
    skip = skip or set()
    src_dir = rq4_processed() / domain
    dest_dir.mkdir(parents=True, exist_ok=True)
    for pattern in CLEAN_FILES:
        name = pattern.format(d=domain)
        if name in skip:
            continue
        src = src_dir / name
        if src.exists():
            safe_symlink(src, dest_dir / name)
