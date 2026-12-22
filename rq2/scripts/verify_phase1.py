"""Phase 1 gate: real seeds, resolving symlinks, ABC ⊆ chunks, dim 1024."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from scripts.utils import data_path, global_config, read_jsonl

STUB_IDS = {"C0001", "C0002"}
EXPECTED = {
    "D1": {"concepts": 217, "relations": 351, "docs": 32, "chunks": 634},
    "D2": {"concepts": 867, "relations": 977, "docs": 506, "chunks": 13634},
    "D3": {"concepts": 149, "relations": 2211, "docs": 330, "chunks": 46567},
}


def _count_jsonl(path: Path) -> int:
    with open(path, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def main() -> int:
    cfg = global_config()
    processed = data_path("processed")
    seed_dir = data_path("gold", "ontology", "seed")
    seed_jsonl = processed / "ontology_seed.jsonl"
    errors: list[str] = []
    report: dict[str, dict] = {}

    if not seed_jsonl.is_file():
        errors.append(f"missing {seed_jsonl}")
        print("FAIL: ontology_seed.jsonl missing")
        return 1

    seeds = {rec["domain"]: rec for rec in read_jsonl(seed_jsonl)}
    for domain, spec in cfg["domains"].items():
        exp = EXPECTED[domain]
        row: dict = {"name": spec["name"]}
        assets = {
            "chunks": processed / f"chunks_{domain}.jsonl",
            "documents": processed / f"documents_{domain}.jsonl",
            "embeddings": processed / f"embeddings_{domain}.parquet",
            "concept_embeddings": processed / f"concept_embeddings_{domain}.parquet",
            "abc": processed / f"abc_{domain}.jsonl",
            "seed_json": seed_dir / f"{domain}_seed.json",
        }
        for key, path in assets.items():
            if not path.exists():
                errors.append(f"{domain} missing {path}")
                continue
            if path.is_symlink() and not path.resolve().exists():
                errors.append(f"{domain} broken symlink {path} -> {path.resolve()}")

        if all(path.exists() for path in assets.values()):
            n_chunks = _count_jsonl(assets["chunks"])
            n_docs = _count_jsonl(assets["documents"])
            n_abc = _count_jsonl(assets["abc"])
            emb = pd.read_parquet(assets["embeddings"], columns=["chunk_id", "embedding"])
            dim = len(emb["embedding"].iloc[0])
            if n_chunks != exp["chunks"]:
                errors.append(f"{domain} chunks {n_chunks} != {exp['chunks']}")
            if n_docs != exp["docs"]:
                errors.append(f"{domain} docs {n_docs} != {exp['docs']}")
            if n_abc != exp["chunks"]:
                errors.append(f"{domain} abc lines {n_abc} != {exp['chunks']}")
            if dim != 1024:
                errors.append(f"{domain} embedding dim {dim} != 1024")

            chunk_ids = {rec["chunk_id"] for rec in read_jsonl(assets["chunks"])}
            abc_ids = {rec["chunk_id"] for rec in read_jsonl(assets["abc"])}
            missing = abc_ids - chunk_ids
            if missing:
                errors.append(f"{domain} {len(missing)} ABC chunk_ids not in chunks")

            row.update(
                {
                    "chunks": n_chunks,
                    "docs": n_docs,
                    "abc": n_abc,
                    "embedding_dim": dim,
                    "abc_unresolved": len(missing),
                    "chunks_resolved": str(assets["chunks"].resolve()),
                }
            )

        seed = seeds.get(domain)
        if seed is None:
            errors.append(f"{domain} missing from ontology_seed.jsonl")
        else:
            n_c = len(seed.get("concepts") or [])
            n_r = len(seed.get("relations") or [])
            ids = {c.get("id") for c in seed.get("concepts") or []}
            row["seed_concepts"] = n_c
            row["seed_relations"] = n_r
            if n_c != exp["concepts"] or n_r != exp["relations"]:
                errors.append(
                    f"{domain} seed {n_c}/{n_r} != {exp['concepts']}/{exp['relations']}"
                )
            if ids <= STUB_IDS or n_c <= 2:
                errors.append(f"{domain} seed is still a stub ({n_c} concepts)")

        seed_file = assets["seed_json"]
        if seed_file.exists():
            disk = json.loads(seed_file.read_text(encoding="utf-8"))
            if len(disk.get("concepts") or []) != exp["concepts"]:
                errors.append(f"{domain} {seed_file.name} concept count mismatch")

        report[domain] = row

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        print("PHASE 1 FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("PHASE 1 PASS: three real seeds, resolving assets, ABC ⊆ chunks, dim 1024")
    return 0


if __name__ == "__main__":
    sys.exit(main())
