"""Symlink RQ1 freeze assets into rq4/data/processed/D{1,2,3}/."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from scripts.domain_paths import parse_domains, processed_dir, rq1_processed_dir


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


def stage_domain(domain: str) -> list[Path]:
    rq1 = rq1_processed_dir(domain)
    dest = processed_dir(domain)
    dest.mkdir(parents=True, exist_ok=True)

    names = [
        f"chunks_{domain}.jsonl",
        f"documents_{domain}.jsonl",
        f"embeddings_{domain}.parquet",
        f"ontology_{domain}.json",
        f"instance_graph_{domain}.json",
        f"concept_dictionary_{domain}.json",
    ]
    links: list[tuple[Path, Path]] = [(dest / name, rq1 / name) for name in names]
    links.append((dest / f"concept_embeddings_{domain}.parquet", rq1 / "concept_embeddings.parquet"))

    staged = []
    for link, target in links:
        _rel_symlink(link, target)
        print(f"  {link} -> {target}")
        staged.append(link)
    return staged


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage RQ1 assets into rq4/data/processed/D{1,2,3}/")
    parser.add_argument("--domain", default="all", help="D1, D2, D3, or all")
    args = parser.parse_args()
    print("Staging RQ1 assets into rq4/data/processed (read-only sources)")
    for domain in parse_domains(args.domain):
        print(domain)
        stage_domain(domain)


if __name__ == "__main__":
    main()
