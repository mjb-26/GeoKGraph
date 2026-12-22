"""Symlink RQ1 freeze assets into rq2/data/processed/."""
from __future__ import annotations

from pathlib import Path

from scripts.utils import REPO_ROOT, data_path, global_config


def _rel_symlink(link: Path, target: Path) -> None:
    if not target.exists():
        raise FileNotFoundError(f"RQ1 asset missing: {target}")
    link.parent.mkdir(parents=True, exist_ok=True)
    dest = Path(os_relpath(target, link.parent))
    if link.is_symlink() or link.exists():
        if link.is_symlink() and link.resolve() == target.resolve():
            return
        link.unlink()
    link.symlink_to(dest)


def os_relpath(target: Path, start: Path) -> str:
    return os_path_rel(target, start)


def os_path_rel(target: Path, start: Path) -> str:
    import os

    return os.path.relpath(target, start)


def stage_domain(domain: str) -> list[Path]:
    cfg = global_config()["domains"][domain]
    processed = data_path("processed")
    rq1_processed = (REPO_ROOT / cfg["rq1_processed"]).resolve()
    rq1_abc = (REPO_ROOT / cfg["rq1_abc"]).resolve()

    links = [
        (processed / f"chunks_{domain}.jsonl", rq1_processed / f"chunks_{domain}.jsonl"),
        (processed / f"documents_{domain}.jsonl", rq1_processed / f"documents_{domain}.jsonl"),
        (processed / f"embeddings_{domain}.parquet", rq1_processed / f"embeddings_{domain}.parquet"),
        (
            processed / f"concept_embeddings_{domain}.parquet",
            rq1_processed / "concept_embeddings.parquet",
        ),
        (processed / f"abc_{domain}.jsonl", rq1_abc),
    ]
    for link, target in links:
        _rel_symlink(link, target)
        print(f"  {link.name} -> {target}")
    return [link for link, _ in links]


def main() -> None:
    print("Staging RQ1 assets into rq2/data/processed (read-only sources)")
    for domain in global_config()["domains"]:
        print(domain)
        stage_domain(domain)


if __name__ == "__main__":
    main()
