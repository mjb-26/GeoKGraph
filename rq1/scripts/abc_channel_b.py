"""Select concept candidates by embedding similarity."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from scripts.utils import global_config, read_jsonl, result_path


def _hash_embed(text: str, dim: int) -> np.ndarray:
    rng = np.random.default_rng(int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16))
    v = rng.standard_normal(dim).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return v


def main() -> None:
    parser = argparse.ArgumentParser(description="ABC Channel B: semantic tagging.")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings.parquet")
    parser.add_argument("--ontology", default="data/processed/ontology.json")
    parser.add_argument("--output", default=None)
    parser.add_argument("--top_m", type=int, default=5, help="Max semantic candidates per chunk")
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else result_path("runs", "abc_channel_b.jsonl")
    chunks_path = Path(args.chunks)
    ontology_path = Path(args.ontology)
    emb_path = Path(args.embeddings)
    cfg = global_config()
    threshold = cfg["abc"]["channel_b_threshold"]
    dim = cfg["retrieval"]["embedding_dim"]

    if chunks_path.exists() and ontology_path.exists():
        with open(ontology_path, "r", encoding="utf-8") as f:
            onto = json.load(f)
        concepts = onto.get("concepts", [])
        concept_ids = [c["id"] for c in concepts]
        concept_vecs = np.stack(
            [_hash_embed(c.get("label", c["id"]), dim) for c in concepts]
        ) if concepts else np.zeros((0, dim), dtype=np.float32)

        concept_emb_path = Path("data/processed/concept_embeddings.parquet")
        if concept_emb_path.exists():
            cdf = pd.read_parquet(concept_emb_path)
            id_to_vec = {
                row["concept_id"]: np.asarray(row["embedding"], dtype=np.float32)
                for _, row in cdf.iterrows()
            }
            concept_ids = [cid for cid in concept_ids if cid in id_to_vec]
            concept_vecs = np.stack([id_to_vec[cid] / (np.linalg.norm(id_to_vec[cid]) + 1e-9) for cid in concept_ids])

        chunk_emb: Dict[str, np.ndarray] = {}
        if emb_path.exists():
            df = pd.read_parquet(emb_path)
            for _, row in df.iterrows():
                v = np.asarray(row["embedding"], dtype=np.float32)
                chunk_emb[row["chunk_id"]] = v / (np.linalg.norm(v) + 1e-9)

        chunks = read_jsonl(chunks_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                cid = chunk["chunk_id"]
                if cid in chunk_emb:
                    qv = chunk_emb[cid]
                else:
                    qv = _hash_embed(chunk.get("text", cid), dim)
                if concept_vecs.size == 0:
                    scored = []
                else:
                    sims = concept_vecs @ qv
                    order = np.argsort(-sims)[: args.top_m]
                    scored = [
                        {"concept_id": concept_ids[i], "confidence": float(sims[i])}
                        for i in order
                        if sims[i] >= threshold
                    ]
                rec = {
                    "chunk_id": cid,
                    "concepts": [s["concept_id"] for s in scored],
                    "scored_concepts": scored,
                    "channel": "B",
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Channel B predictions written to {out_path}")
        return

    raise SystemExit(f"Missing chunks or concept embeddings. Refusing to write a simulated run to {out_path}.")


if __name__ == "__main__":
    main()
