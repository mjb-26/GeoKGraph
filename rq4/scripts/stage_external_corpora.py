"""Prepare domain corpora for HippoRAG 2 and Microsoft GraphRAG."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from scripts.stage_petroleum_md import RAW_PETROLEUM, convert as convert_petroleum
from scripts.utils import REPO_ROOT, result_path

BASE = REPO_ROOT / "external_baselines"
DATA = REPO_ROOT.parent / "data"

SOURCES = {
    "D1": DATA / "petroleum",
    "D2": DATA / "global-CuAu-deposit",
    "D3": DATA / "structural-geology",
}

RQ1_EXPECTED = {"D1": 32, "D2": 506, "D3": 330}

D3_SKIP_NAMES = {"ingestin_index.md"}


def corpus_dir(domain: str) -> Path:
    return BASE / f"corpus_{domain.lower()}"


def _unique_name(src: Path, root: Path, used: set[str]) -> str:
    name = src.name
    if name not in used:
        used.add(name)
        return name
    rel = src.relative_to(root)
    prefix = "__".join(rel.parts[:-1]).replace(" ", "_")
    alt = f"{prefix}__{name}" if prefix else name
    if alt not in used:
        used.add(alt)
        return alt
    digest = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()[:8]
    hashed = f"{src.stem}_{digest}{src.suffix}"
    used.add(hashed)
    return hashed


def _rel_symlink(link: Path, target: Path) -> None:
    dest = os.path.relpath(target, link.parent)
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(dest)


def _clear_md(dest: Path) -> int:
    n = 0
    if not dest.exists():
        return 0
    for p in dest.glob("*.md"):
        p.unlink()
        n += 1
    return n


def _iter_source_md(domain: str) -> list[Path]:
    root = SOURCES[domain]
    files = sorted(root.rglob("*.md"))
    if domain == "D3":
        files = [
            p
            for p in files
            if p.name not in D3_SKIP_NAMES and not p.name.startswith("README")
        ]
    return files


def stage_symlink_domain(domain: str) -> dict:
    root = SOURCES[domain]
    dest = corpus_dir(domain)
    dest.mkdir(parents=True, exist_ok=True)
    removed = _clear_md(dest)
    used: set[str] = set()
    files = []
    collisions = 0
    for src in _iter_source_md(domain):
        name = _unique_name(src, root, used)
        if name != src.name:
            collisions += 1
        link = dest / name
        _rel_symlink(link, src)
        files.append({"name": name, "source": str(src.relative_to(root)), "link": True})
    return {
        "domain": domain,
        "source": str(root),
        "dest": str(dest),
        "n_files": len(files),
        "n_symlinks": len(files),
        "n_converted": 0,
        "n_name_collisions": collisions,
        "cleared_previous_md": removed,
        "files": files,
    }


def stage_d1() -> dict:
    dest = corpus_dir("D1")
    dest.mkdir(parents=True, exist_ok=True)
    removed = _clear_md(dest)
    used: set[str] = set()
    files = []
    collisions = 0
    for src in sorted(RAW_PETROLEUM.rglob("*.md")):
        name = _unique_name(src, RAW_PETROLEUM, used)
        if name != src.name:
            collisions += 1
        _rel_symlink(dest / name, src)
        files.append({"name": name, "source": str(src.relative_to(RAW_PETROLEUM)), "link": True})
    converted = convert_petroleum(dest, RAW_PETROLEUM)
    for rec in converted:
        if rec["status"] != "converted":
            continue
        files.append(
            {
                "name": rec["output"],
                "source": rec["source"],
                "link": False,
                "converted_from": "jsonl",
                "chars": rec["chars"],
            }
        )
    return {
        "domain": "D1",
        "source": str(RAW_PETROLEUM),
        "dest": str(dest),
        "n_files": len(files),
        "n_symlinks": sum(1 for f in files if f.get("link")),
        "n_converted": sum(1 for f in files if f.get("converted_from") == "jsonl"),
        "n_name_collisions": collisions,
        "cleared_previous_md": removed,
        "converted": converted,
        "files": files,
    }


def write_manifest(reports: list[dict]) -> Path:
    summary = {
        "phase": 2,
        "frozen": datetime.now(timezone.utc).isoformat(),
        "note": "Full-corpus MD staging for HippoRAG 2 and Microsoft GraphRAG. Not the 50-doc pilot.",
        "neo4j": "none — file storage only",
        "expected_rq1": RQ1_EXPECTED,
        "domains": {},
    }
    for rep in reports:
        domain = rep["domain"]
        n = rep["n_files"]
        expected = RQ1_EXPECTED[domain]
        summary["domains"][domain] = {
            "n_files": n,
            "rq1_docs": expected,
            "delta": n - expected,
            "n_symlinks": rep["n_symlinks"],
            "n_converted": rep["n_converted"],
            "n_name_collisions": rep["n_name_collisions"],
            "source": rep["source"],
            "dest": rep["dest"],
            "converted": rep.get("converted", []),
        }
    out = result_path("manifest", "phase2_corpora.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", default="all", help="D1, D2, D3, or all")
    args = ap.parse_args()
    wanted = ["D1", "D2", "D3"] if args.domain.strip().lower() == "all" else [args.domain.strip()]
    reports = []
    for domain in wanted:
        print(domain)
        if domain == "D1":
            reports.append(stage_d1())
        elif domain in ("D2", "D3"):
            reports.append(stage_symlink_domain(domain))
        else:
            raise SystemExit(f"unknown domain {domain}")
        r = reports[-1]
        print(
            f"  {r['n_files']} files "
            f"(symlinks={r['n_symlinks']} converted={r['n_converted']} "
            f"collisions={r['n_name_collisions']}) -> {r['dest']}"
        )
    if set(wanted) == {"D1", "D2", "D3"}:
        out = write_manifest(reports)
        print(f"manifest -> {out}")
        for d, block in json.loads(out.read_text()).get("domains", {}).items():
            print(f"  {d}: {block['n_files']} files (RQ1 {block['rq1_docs']}, delta {block['delta']})")


if __name__ == "__main__":
    main()
