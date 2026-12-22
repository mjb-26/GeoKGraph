"""Embed concept dictionary entries with BGE-M3."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import data_path, domain_processed_dir, ensure_dir, global_config  # noqa: E402


LOCAL_BGE_M3 = Path("models/bge-m3")


def resolve_model_name(name: str | None) -> str:
    if name and Path(name).exists():
        return name
    if LOCAL_BGE_M3.exists():
        return str(LOCAL_BGE_M3)
    return name or "BAAI/bge-m3"


def embed_concepts(concept_dict_path: str, output_path: str, model_name: str | None = None, threads: int = 16) -> None:
    from sentence_transformers import SentenceTransformer
    import torch

    model_name = resolve_model_name(model_name)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(max(1, threads // 2))

    with open(concept_dict_path, "r", encoding="utf-8") as f:
        concepts = json.load(f)

    print(f"Loading {model_name} on CPU ({threads} threads)...")
    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = 256

    texts = []
    concept_ids = []
    for c in concepts:
        cid = c.get("concept_id") or c.get("id")
        label = c.get("label", "")
        aliases = c.get("aliases", [])
        if aliases:
            text = f"{label} ({', '.join(aliases)})"
        else:
            text = label
        texts.append(text)
        concept_ids.append(cid)

    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    dt = time.time() - t0
    print(f"Encoded {len(texts)} concepts in {dt:.2f}s")

    df = pd.DataFrame(
        {
            "concept_id": concept_ids,
            "embedding": [emb.tolist() for emb in embeddings],
        }
    )
    ensure_dir(Path(output_path).parent)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df)} concept embeddings to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", default="D1", choices=["D1", "D2", "D3", "d1", "d2", "d3"])
    parser.add_argument("--input", default=None, help="Input concept dictionary JSON path")
    parser.add_argument("--output", default=None, help="Output parquet path")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    domain = args.domain.upper()
    p_dir = domain_processed_dir(domain)
    inp = args.input or str(p_dir / f"concept_dictionary_{domain}.json")
    out = args.output or str(p_dir / "concept_embeddings.parquet")

    embed_concepts(inp, out, threads=args.threads)


if __name__ == "__main__":
    main()
