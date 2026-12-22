"""Phase 1 gate: RQ1 assets resolve, dim 1024, schemas frozen."""
from __future__ import annotations

import json
import sys

import pandas as pd

from scripts.domain_paths import (
    DOMAIN_IDS,
    chunks_path,
    concept_embeddings_path,
    documents_path,
    embeddings_path,
    ontology_path,
    schema_attributes_path,
    schema_relations_path,
)
from scripts.utils import global_config

EXPECTED = {
    "D1": {"docs": 32, "chunks": 634, "concepts": 217, "relations": 351},
    "D2": {"docs": 506, "chunks": 13634, "concepts": 867, "relations": 977},
    "D3": {"docs": 330, "chunks": 46567, "concepts": 149, "relations": 2211},
}


def _count_jsonl(path) -> int:
    with open(path, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def main() -> int:
    errors: list[str] = []
    report: dict[str, dict] = {}
    cfg = global_config()

    for domain in DOMAIN_IDS:
        exp = EXPECTED[domain]
        assets = {
            "chunks": chunks_path(domain),
            "documents": documents_path(domain),
            "embeddings": embeddings_path(domain),
            "concept_embeddings": concept_embeddings_path(domain),
            "ontology": ontology_path(domain),
            "schema_attributes": schema_attributes_path(domain),
            "schema_relations": schema_relations_path(domain),
        }
        row: dict = {"name": cfg["domains"][domain]["name"]}
        for key, path in assets.items():
            if not path.exists():
                errors.append(f"{domain} missing {path}")
            elif path.is_symlink() and not path.resolve().exists():
                errors.append(f"{domain} broken symlink {path}")

        if all(p.exists() for p in assets.values()):
            n_chunks = _count_jsonl(assets["chunks"])
            n_docs = _count_jsonl(assets["documents"])
            ont = json.loads(assets["ontology"].read_text(encoding="utf-8"))
            n_c = len(ont.get("concepts") or [])
            n_r = len(ont.get("relations") or [])
            emb = pd.read_parquet(assets["embeddings"], columns=["chunk_id", "embedding"])
            dim = len(emb["embedding"].iloc[0])
            attrs = json.loads(assets["schema_attributes"].read_text(encoding="utf-8"))
            rels = json.loads(assets["schema_relations"].read_text(encoding="utf-8"))
            if n_chunks != exp["chunks"]:
                errors.append(f"{domain} chunks {n_chunks} != {exp['chunks']}")
            if n_docs != exp["docs"]:
                errors.append(f"{domain} docs {n_docs} != {exp['docs']}")
            if n_c != exp["concepts"] or n_r != exp["relations"]:
                errors.append(
                    f"{domain} ontology {n_c}/{n_r} != {exp['concepts']}/{exp['relations']}"
                )
            if dim != 1024:
                errors.append(f"{domain} embedding dim {dim} != 1024")
            if not attrs or not rels:
                errors.append(f"{domain} empty schema")
            if domain == "D2" and (len(attrs) != 58 or len(rels) != 73):
                errors.append(f"D2 schema {len(attrs)}/{len(rels)} != 58/73")
            row.update(
                {
                    "chunks": n_chunks,
                    "docs": n_docs,
                    "ontology_concepts": n_c,
                    "ontology_relations": n_r,
                    "embedding_dim": dim,
                    "schema_types": len(attrs),
                    "schema_patterns": len(rels),
                    "chunks_resolved": str(assets["chunks"].resolve()),
                }
            )
        report[domain] = row

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        print("PHASE 1 FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("PHASE 1 PASS: resolving RQ1 assets, dim 1024, schemas frozen")
    return 0


if __name__ == "__main__":
    sys.exit(main())
