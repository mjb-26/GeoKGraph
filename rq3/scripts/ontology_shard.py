"""Ontology sharding for RQ3: assign each chunk its most relevant schema slice."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from scripts.domain_paths import (
    chunks_path,
    concept_embeddings_path,
    embeddings_path,
    ontology_path,
    require_domain,
)
from scripts.schema_validate import SchemaValidator


class ShardAssigner:
    def __init__(self, domain: str, top_m: int = 20):
        self.domain = require_domain(domain)
        self.top_m = top_m
        self.validator = SchemaValidator(domain=self.domain)

        ont = json.loads(ontology_path(self.domain).read_text(encoding="utf-8"))
        label_by_id = {c["id"]: c.get("label", "") for c in ont["concepts"]}

        ce = pd.read_parquet(concept_embeddings_path(self.domain))
        emb_by_label = {}
        for _, r in ce.iterrows():
            lab = label_by_id.get(r["concept_id"])
            if lab:
                emb_by_label[lab] = np.asarray(r["embedding"], dtype=np.float32)

        self.types = [t for t in self.validator.type_vocab if t in emb_by_label]
        missing = [t for t in self.validator.type_vocab if t not in emb_by_label]
        if missing:
            print(f"[shard {self.domain}] {len(missing)} schema types without embedding "
                  f"(excluded): {missing[:5]}")
        if not self.types:
            raise RuntimeError(f"{self.domain}: no schema types matched concept embeddings")
        self.type_mat = np.stack([emb_by_label[t] for t in self.types]).astype(np.float32)

        ce_chunks = pd.read_parquet(embeddings_path(self.domain))
        self.chunk_ids = ce_chunks["chunk_id"].tolist()
        self.chunk_mat = np.stack(ce_chunks["embedding"].to_numpy()).astype(np.float32)
        self._pos = {c: i for i, c in enumerate(self.chunk_ids)}

    def shard_types(self, chunk_id: str) -> list[str]:
        i = self._pos.get(chunk_id)
        if i is None:
            return []
        sims = self.type_mat @ self.chunk_mat[i]
        m = min(self.top_m, len(self.types))
        idx = np.argpartition(-sims, m - 1)[:m]
        idx = idx[np.argsort(-sims[idx])]
        return [self.types[j] for j in idx]

    def shard_for(self, chunk_id: str) -> dict:
        types = self.shard_types(chunk_id)
        tset = set(types)
        patterns = [p for p in self.validator.patterns
                    if p["本体A"] in tset or p["本体B"] in tset]
        return {"chunk_id": chunk_id, "types": types, "relation_patterns": patterns}


def main() -> None:
    ap = argparse.ArgumentParser(description="Assign ontology shards to chunks.")
    ap.add_argument("--domain", required=True, help="D1|D2|D3")
    ap.add_argument("--top-m", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    domain = require_domain(args.domain)
    assigner = ShardAssigner(domain, top_m=args.top_m)
    chunks = [json.loads(l) for l in open(chunks_path(domain), encoding="utf-8") if l.strip()]
    if args.limit:
        chunks = chunks[: args.limit]

    from scripts.utils import data_path
    out = data_path("processed", f"shards_{domain}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    n_patterns = []
    with open(out, "w", encoding="utf-8") as f:
        for ch in chunks:
            shard = assigner.shard_for(ch["chunk_id"])
            n_patterns.append(len(shard["relation_patterns"]))
            f.write(json.dumps(shard, ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} shards -> {out}; "
          f"mean patterns/shard = {np.mean(n_patterns):.1f} "
          f"(full schema = {len(assigner.validator.patterns)})")


if __name__ == "__main__":
    main()
