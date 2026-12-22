"""Embed condition-specific inputs for the cascade."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.cascade_paths import condition_dir, rq4_processed
from scripts.utils import global_config, read_jsonl


def resolve_model() -> str:
    cfg = global_config()["retrieval"]
    snap = Path(cfg.get("local_snapshot", ""))
    if snap.exists():
        return str(snap)
    return cfg.get("embedding_model") or "BAAI/bge-m3"


def embed_texts(texts: list[str], batch_size: int = 32, threads: int = 16) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    import torch

    torch.set_num_threads(threads)
    model = SentenceTransformer(resolve_model(), device="cpu")
    model.max_seq_length = 512
    t0 = time.time()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    print(f"  encoded {len(texts)} in {time.time() - t0:.1f}s")
    return vecs


def embed_chunks(condition: str, domain: str) -> Path:
    dest = condition_dir(condition, domain)
    chunks = read_jsonl(dest / f"chunks_{domain}.jsonl")
    out = dest / f"embeddings_{domain}.parquet"
    if out.exists() and len(pd.read_parquet(out)) == len(chunks):
        print(f"  {condition}/{domain} chunks already embedded ({len(chunks)})")
        return out
    vecs = embed_texts([c.get("text", "") for c in chunks])
    df = pd.DataFrame({"chunk_id": [c["chunk_id"] for c in chunks], "embedding": list(vecs)})
    df.to_parquet(out, index=False)
    print(f"  wrote {out}")
    return out


def embed_changed_triples(condition: str, domain: str) -> Path:
    dest = condition_dir(condition, domain)
    triples = read_jsonl(dest / f"universal_triples_{domain}.jsonl")
    out = dest / f"triple_embeddings_{domain}.parquet"
    clean_pq = rq4_processed() / domain / f"triple_embeddings_{domain}.parquet"
    clean_map = {}
    if clean_pq.exists():
        cdf = pd.read_parquet(clean_pq)
        clean_map = {str(r.triple_id): r.embedding for r in cdf.itertuples(index=False)}

    existing = {}
    if out.exists():
        edf = pd.read_parquet(out)
        existing = {str(r.triple_id): r.embedding for r in edf.itertuples(index=False)}

    pending = []
    kept = {}
    n_changed = sum(1 for t in triples if t.get("l3_surface_changed"))
    # Reuse clean embeddings for retrieval but pass corrupted text to the model.
    reuse_changed = n_changed > 5000
    for t in triples:
        tid = t["triple_id"]
        if tid in existing:
            kept[tid] = existing[tid]
            continue
        if (t.get("l3_surface_changed") or tid not in clean_map) and not reuse_changed:
            pending.append(t)
        elif tid in clean_map:
            kept[tid] = clean_map[tid]
        else:
            pending.append(t)
    if reuse_changed:
        print(f"  {condition}/{domain}: reusing clean embeddings for {n_changed} surface-changed triples (lean D2)")
    print(f"  {condition}/{domain}: {len(triples)} triples, {len(pending)} to encode, {len(kept)} reused")
    if pending:
        texts = [t.get("surface") or f"{t['head']} --{t['relation']}--> {t['tail']}" for t in pending]
        vecs = embed_texts(texts, batch_size=32)
        for t, v in zip(pending, vecs):
            kept[t["triple_id"]] = v.tolist()
    ordered = [t["triple_id"] for t in triples if t["triple_id"] in kept]
    df = pd.DataFrame({"triple_id": ordered, "embedding": [kept[i] for i in ordered]})
    df.to_parquet(out, index=False)
    print(f"  wrote {out} ({len(df)})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--what", choices=["chunks", "triples", "both"], default="both")
    args = ap.parse_args()
    if args.what in ("chunks", "both"):
        chunk_p = condition_dir(args.condition, args.domain) / f"chunks_{args.domain}.jsonl"
        if chunk_p.exists() and not chunk_p.is_symlink():
            embed_chunks(args.condition, args.domain)
    if args.what in ("triples", "both"):
        trip_p = condition_dir(args.condition, args.domain) / f"universal_triples_{args.domain}.jsonl"
        if trip_p.exists() and not trip_p.is_symlink():
            embed_changed_triples(args.condition, args.domain)


if __name__ == "__main__":
    main()
