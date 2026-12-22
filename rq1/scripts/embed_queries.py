"""Embed retrieval queries with BGE-M3."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import domain_gold_dir, domain_processed_dir, ensure_dir, read_jsonl  # noqa: E402

LOCAL_BGE_M3 = Path("models/bge-m3")


def resolve_model_name(name: str | None) -> str:
    if name and Path(name).exists():
        return name
    if LOCAL_BGE_M3.exists():
        return str(LOCAL_BGE_M3)
    return name or "BAAI/bge-m3"


def embed_queries(queries_path: str, output_path: str, model_name: str | None = None, threads: int = 16) -> None:
    from sentence_transformers import SentenceTransformer
    import torch

    model_name = resolve_model_name(model_name)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(max(1, threads // 2))

    queries = read_jsonl(queries_path)
    if not queries:
        raise SystemExit(f"No queries found in {queries_path}")

    print(f"Loading {model_name} on CPU ({threads} threads)...")
    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = 256

    texts = [q.get("query_text") or q.get("concept_label", "") for q in queries]
    query_ids = [q["query_id"] for q in queries]

    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    dt = time.time() - t0
    print(f"Encoded {len(texts)} queries in {dt:.2f}s")

    df = pd.DataFrame(
        {
            "query_id": query_ids,
            "chunk_id": query_ids,
            "embedding": [emb.tolist() for emb in embeddings],
        }
    )
    ensure_dir(Path(output_path).parent)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df)} query embeddings to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default="D1", choices=["D1", "D2", "D3", "d1", "d2", "d3"])
    parser.add_argument("--input", default=None, help="Input queries JSONL path")
    parser.add_argument("--output", default=None, help="Output parquet path")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    domain = args.domain.upper()
    g_dir = domain_gold_dir(domain)
    p_dir = domain_processed_dir(domain)
    inp = args.input or str(g_dir / f"queries_{domain}.jsonl")
    out = args.output or str(p_dir / "query_embeddings.parquet")

    embed_queries(inp, out, threads=args.threads)


if __name__ == "__main__":
    main()
