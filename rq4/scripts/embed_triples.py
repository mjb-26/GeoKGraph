"""Embed universal triple surface forms with the RQ1 BGE-M3 snapshot."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.domain_paths import (
    parse_domains,
    set_asset_root,
    triple_embeddings_path,
    triples_path,
)
from scripts.utils import global_config, read_jsonl

LOCAL_BGE_M3 = Path(
    "models/bge-m3"
)


def resolve_model_name(name: str | None = None) -> str:
    cfg = global_config()["retrieval"]
    snap = Path(cfg.get("local_snapshot") or LOCAL_BGE_M3)
    if name and Path(name).exists():
        return name
    if snap.exists():
        return str(snap)
    return name or cfg.get("embedding_model") or "BAAI/bge-m3"


def _load_existing(path: Path) -> dict[str, list[float]]:
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    return {str(r.triple_id): r.embedding for r in df.itertuples(index=False)}


def embed_domain(domain: str, batch_size: int = 32, threads: int = 16) -> Path:
    from sentence_transformers import SentenceTransformer
    import torch

    triples = read_jsonl(triples_path(domain))
    if not triples:
        raise FileNotFoundError(f"No triples for {domain}. Run build_universal_triples.py first.")
    out = triple_embeddings_path(domain)
    existing = _load_existing(out)
    pending = [t for t in triples if t["triple_id"] not in existing]
    print(f"  {domain}: {len(triples)} triples, {len(existing)} already embedded, {len(pending)} to encode")
    if not pending:
        print(f"  {domain}: nothing to do -> {out}")
        return out

    model_name = resolve_model_name()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(max(1, threads // 2))
    print(f"  Loading {model_name} on CPU ({threads} threads)...")
    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = 256

    texts = [t.get("surface") or f"{t['head']} --{t['relation']}--> {t['tail']}" for t in pending]
    t0 = time.time()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    print(f"  Encoded {len(texts)} triples in {time.time() - t0:.1f}s")

    for t, v in zip(pending, vecs):
        existing[t["triple_id"]] = v.tolist()

    ordered_ids = [t["triple_id"] for t in triples if t["triple_id"] in existing]
    df = pd.DataFrame(
        {
            "triple_id": ordered_ids,
            "embedding": [existing[i] for i in ordered_ids],
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"  {domain}: wrote {len(df)} embeddings -> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed universal triples with BGE-M3")
    parser.add_argument("--domain", default="D1", help="D1, D2, D3, or all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--asset-root", default="", help="Optional condition-local processed root")
    args = parser.parse_args()
    if args.asset_root:
        set_asset_root(args.asset_root)
    for domain in parse_domains(args.domain):
        embed_domain(domain, batch_size=args.batch_size, threads=args.threads)


if __name__ == "__main__":
    main()
