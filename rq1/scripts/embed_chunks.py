"""Embed chunks with BGE-M3. Simulation produces random vectors for testing only."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import data_path, global_config, read_jsonl, set_seed  # noqa: E402


LOCAL_BGE_M3 = Path("models/bge-m3")


def resolve_model_name(name: str | None) -> str:
    if name and Path(name).exists():
        return name
    if LOCAL_BGE_M3.exists():
        return str(LOCAL_BGE_M3)
    return name or "BAAI/bge-m3"


def embed_real(chunks, model_name: str, batch_size: int, max_length: int, threads: int) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    device = "cpu"
    try:
        import torch

        if device == "cpu" and threads > 0:
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(max(1, threads // 2))
        if torch.cuda.is_available():
            device = "cuda"
    except ImportError:
        pass

    print(f"Loading {model_name} on {device} … (first run downloads ~2.3 GB)")
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_length

    texts = [c["text"] for c in chunks]
    t0 = time.time()
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    dt = time.time() - t0
    print(f"Encoded {len(chunks)} chunks in {dt:.1f}s ({len(chunks)/max(dt,1e-9):.2f} chunks/s)")
    return emb


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed chunks.")
    parser.add_argument("--chunks", default="data/processed/chunks.jsonl")
    parser.add_argument("--output", default="data/processed/embeddings.parquet")
    parser.add_argument("--model", default=None, help="Override embedding model name")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=1024, help="Max tokens per chunk")
    parser.add_argument("--threads", type=int, default=32, help="Torch CPU threads (per worker)")
    parser.add_argument("--limit", type=int, default=None, help="Only embed first N chunks (smoke test)")
    parser.add_argument("--simulate", action="store_true", help="Write random vectors (planning only)")
    parser.add_argument("--shard", type=int, default=None, help="Shard index (0-based) of --num-shards")
    parser.add_argument("--num-shards", type=int, default=1, help="Total shards for multiprocessing")
    parser.add_argument("--merge", action="store_true", help="Merge shard part files into --output")
    args = parser.parse_args()

    cfg = global_config()
    dim = cfg["retrieval"]["embedding_dim"]
    model_name = resolve_model_name(args.model or cfg["retrieval"].get("embedding_model"))

    if args.merge:
        parts = []
        for i in range(args.num_shards):
            part_path = f"{args.output}.shard{i}.parquet"
            if not os.path.exists(part_path):
                raise SystemExit(f"Missing shard file: {part_path}")
            parts.append(pd.read_parquet(part_path))
        df = pd.concat(parts, ignore_index=True)
        df = df.drop_duplicates(subset="chunk_id", keep="first").reset_index(drop=True)
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        df.to_parquet(args.output, index=False)
        print(f"Merged {args.num_shards} shards -> {args.output} ({len(df)} rows x {len(df['embedding'].iloc[0])} dim)")
        return

    chunks = read_jsonl(args.chunks)
    if args.limit:
        chunks = chunks[: args.limit]

    out_path = args.output
    if args.shard is not None:
        n = args.num_shards
        chunks = [c for i, c in enumerate(chunks) if i % n == args.shard]
        out_path = f"{args.output}.shard{args.shard}.parquet"
        print(f"Shard {args.shard}/{n}: {len(chunks)} chunks -> {out_path}")

    if args.simulate:
        rng = set_seed(cfg["project"]["seed"])
        embeddings = rng.random((len(chunks), dim)).astype(np.float32)
        print(f"SIMULATION: random vectors ({len(chunks)} x {dim})")
    else:
        embeddings = embed_real(chunks, model_name, args.batch_size, args.max_length, args.threads)

    df = pd.DataFrame(
        {
            "chunk_id": [c["chunk_id"] for c in chunks],
            "embedding": list(embeddings),
        }
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Embeddings ({len(chunks)} x {embeddings.shape[1]}) written to {out_path}")


if __name__ == "__main__":
    main()
