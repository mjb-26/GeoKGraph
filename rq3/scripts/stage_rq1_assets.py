"""Symlink RQ1 freeze assets into rq3/data/processed/."""
from __future__ import annotations

import os
from pathlib import Path

from scripts.domain_paths import DOMAIN_IDS
from scripts.utils import REPO_ROOT, data_path, global_config

GENERIC_LEFTOVERS = (
    "chunks.jsonl",
    "ontology.json",
    "instance_graph.json",
    "embeddings_D2.parquet",
    "concept_embeddings.parquet",
)


def _rel_symlink(link: Path, target: Path) -> None:
    if not target.exists():
        raise FileNotFoundError(f"RQ1 asset missing: {target}")
    link.parent.mkdir(parents=True, exist_ok=True)
    dest = os.path.relpath(target, link.parent)
    if link.is_symlink() or link.exists():
        if link.is_symlink() and link.resolve() == target.resolve():
            return
        link.unlink()
    link.symlink_to(dest)


def _retire_generic_links() -> None:
    processed = data_path("processed")
    for name in GENERIC_LEFTOVERS:
        link = processed / name
        if link.is_symlink() or link.exists():
            if name.startswith("schema_"):
                continue
            if link.is_symlink():
                print(f"  retire generic link {link.name} -> {link.resolve()}")
                link.unlink()


def stage_domain(domain: str) -> list[Path]:
    cfg = global_config()["domains"][domain]
    processed = data_path("processed")
    rq1_processed = (REPO_ROOT / cfg["rq1_processed"]).resolve()

    links = [
        (processed / f"chunks_{domain}.jsonl", rq1_processed / f"chunks_{domain}.jsonl"),
        (processed / f"documents_{domain}.jsonl", rq1_processed / f"documents_{domain}.jsonl"),
        (processed / f"embeddings_{domain}.parquet", rq1_processed / f"embeddings_{domain}.parquet"),
        (
            processed / f"concept_embeddings_{domain}.parquet",
            rq1_processed / "concept_embeddings.parquet",
        ),
        (processed / f"ontology_{domain}.json", rq1_processed / f"ontology_{domain}.json"),
    ]
    for link, target in links:
        _rel_symlink(link, target)
        print(f"  {link.name} -> {target}")
    return [link for link, _ in links]


def main() -> None:
    print("Staging RQ1 assets into rq3/data/processed (read-only sources)")
    _retire_generic_links()
    for domain in DOMAIN_IDS:
        print(domain)
        stage_domain(domain)


if __name__ == "__main__":
    main()
