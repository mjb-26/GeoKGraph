"""Build lean L1/L2/L3 bundles. Never writes into RQ1–RQ4 processed dirs."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.build_l1_corpus import build_d1
from scripts.build_l2_ontology import write_ontology
from scripts.build_l3_graph import build_domain as build_l3
from scripts.cascade_paths import (
    cascade_root,
    condition_dir,
    file_sha256,
    link_clean_files,
    rq4_processed,
    sha16,
)
from scripts.embed_condition import embed_changed_triples, embed_chunks
from scripts.expand_l1l2_ontology import expand_d1
from scripts.propagation_audit import main as audit
from scripts.utils import result_path


def build_l1_l2_l3() -> None:
    dest = condition_dir("l1_l2_l3", "D1")
    dest.mkdir(parents=True, exist_ok=True)
    l1l2 = condition_dir("l1_l2", "D1")
    l3 = condition_dir("l3_off", "D1")
    for name in ("chunks_D1.jsonl", "embeddings_D1.parquet", "l1_span_map.jsonl", "ontology_D1.json"):
        src = l1l2 / name
        dst = dest / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src.resolve())
    if (l3 / "universal_triples_D1.jsonl").exists():
        src = l3 / "universal_triples_D1.jsonl"
        dst = dest / "universal_triples_D1.jsonl"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())
        te = l3 / "triple_embeddings_D1.parquet"
        if te.exists():
            ted = dest / "triple_embeddings_D1.parquet"
            if ted.exists() or ted.is_symlink():
                ted.unlink()
            ted.symlink_to(te.resolve())
    print(f"L1→L2→L3 D1 assembled -> {dest}")


def link_l1_embeddings() -> None:
    src = condition_dir("l1_off", "D1") / "embeddings_D1.parquet"
    if not src.exists():
        print("L1 embeddings not ready")
        return
    for cond in ("l1_l2", "l1_l2_l3"):
        dest = condition_dir(cond, "D1") / "embeddings_D1.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        dest.symlink_to(src.resolve())
        print(f"linked embeddings -> {dest}")


def hash_conditions() -> dict:
    hashes = {}
    for condition, domains in (
        ("l2_off", ["D1", "D2", "D3"]),
        ("l1_off", ["D1"]),
        ("l3_off", ["D1", "D2"]),
        ("l1_l2", ["D1"]),
        ("l1_l2_l3", ["D1"]),
    ):
        hashes[condition] = {}
        for domain in domains:
            ddir = condition_dir(condition, domain)
            hashes[condition][domain] = {}
            if not ddir.exists():
                continue
            for p in sorted(ddir.iterdir()):
                if p.is_file() and not p.is_symlink() and p.suffix in {".jsonl", ".json", ".parquet"}:
                    hashes[condition][domain][p.name] = sha16(p)
    return hashes


def main() -> None:
    print("Building L2 ontology swaps (D1–D3)...")
    for domain in ("D1", "D2", "D3"):
        write_ontology(domain, "l2_off")

    print("Building L1 D1 synthetic corpus...")
    build_d1("l1_off")
    embed_chunks("l1_off", "D1")

    print("Building L3 calibrated graphs (D1, D2)...")
    build_l3("D1", "l3_off")
    embed_changed_triples("l3_off", "D1")
    build_l3("D2", "l3_off")
    embed_changed_triples("l3_off", "D2")

    print("D1 L1→L2 expansion...")
    expand_d1("l1_off", "l1_l2")

    print("D1 L1→L2→L3 assemble...")
    build_l1_l2_l3()
    link_l1_embeddings()

    print("Propagation audit...")
    audit()

    hashes = hash_conditions()
    out = result_path("manifest", "condition_asset_hashes.json")
    out.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"Asset hashes -> {out}")
    print("Done. RQ4 processed files were not modified.")


if __name__ == "__main__":
    main()
