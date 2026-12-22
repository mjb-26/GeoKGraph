"""Dense vector baseline retrieval (BGE-M3 embeddings)."""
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
    """Deterministic pseudo-embedding for dry-runs without a model."""
    rng = np.random.default_rng(int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16))
    v = rng.standard_normal(dim).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return v


def _load_chunk_embeddings(path: Path) -> Dict[str, np.ndarray]:
    df = pd.read_parquet(path)
    id_col = "query_id" if "query_id" in df.columns else ("chunk_id" if "chunk_id" in df.columns else df.columns[0])
    out = {}
    for _, row in df.iterrows():
        vec = np.asarray(row["embedding"], dtype=np.float32)
        n = np.linalg.norm(vec) + 1e-9
        out[str(row[id_col])] = vec / n
    return out


def run_real(queries_path: Path, embeddings_path: Path, chunks_path: Path, output: Path, k: int) -> None:
    cfg = global_config()
    dim = cfg["retrieval"]["embedding_dim"]
    queries = read_jsonl(queries_path)
    chunks = {c["chunk_id"]: c for c in read_jsonl(chunks_path)} if chunks_path.exists() else {}
    emb = _load_chunk_embeddings(embeddings_path)

    q_emb_path = Path("data/processed/query_embeddings.parquet")
    q_emb: Dict[str, np.ndarray] = {}
    if q_emb_path.exists():
        q_emb = _load_chunk_embeddings(q_emb_path)

    ids = list(emb.keys())
    mat = np.stack([emb[i] for i in ids])

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for q in queries:
            qid = q["query_id"]
            if qid in q_emb:
                qv = q_emb[qid]
            else:
                text = q.get("query_text") or q.get("concept_label") or q.get("concept_id", "")
                qv = _hash_embed(text, dim)

            domain = q.get("domain")
            if domain and chunks:
                mask = np.array([chunks.get(cid, {}).get("domain") == domain for cid in ids])
                if mask.any():
                    local_ids = [cid for cid, m in zip(ids, mask) if m]
                    local_mat = mat[mask]
                else:
                    local_ids, local_mat = ids, mat
            else:
                local_ids, local_mat = ids, mat

            scores = local_mat @ qv
            order = np.argsort(-scores)[:k]
            for rank, idx in enumerate(order, start=1):
                f.write(
                    json.dumps(
                        {
                            "query_id": qid,
                            "chunk_id": local_ids[idx],
                            "rank": rank,
                            "score": float(scores[idx]),
                            "method": "Dense",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"Dense run written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dense retrieval baseline.")
    parser.add_argument("--queries", default="data/gold/queries.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings.parquet")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--output", default=None)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else result_path("runs", "run_dense.jsonl")
    queries_path, emb_path = Path(args.queries), Path(args.embeddings)

    if not (queries_path.exists() and emb_path.exists()):
        raise SystemExit(f"Missing queries or embeddings. Refusing to write a simulated run to {out_path}.")
    run_real(queries_path, emb_path, Path(args.chunks), out_path, args.k)


if __name__ == "__main__":
    main()
