"""BM25 full-text baseline retrieval.

BM25 over chunk text (rank_bm25 if installed, else TF–IDF fallback).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from scripts.utils import read_jsonl, result_path


TOKEN_RE = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff]+")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def bm25_rank(query: str, corpus_tokens: List[List[str]], k: int, k1: float = 1.5, b: float = 0.75) -> List[int]:
    try:
        from rank_bm25 import BM25Okapi

        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(tokenize(query))
        order = np.argsort(-np.asarray(scores))[:k]
        return order.tolist()
    except ImportError:
        # TF–IDF cosine fallback.
        df = Counter()
        for doc in corpus_tokens:
            df.update(set(doc))
        n = len(corpus_tokens)
        idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in df}
        q_tf = Counter(tokenize(query))
        q_vec = {t: (1 + math.log(c)) * idf.get(t, 0.0) for t, c in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores = []
        avgdl = np.mean([len(d) for d in corpus_tokens]) or 1.0
        for doc in corpus_tokens:
            tf = Counter(doc)
            dl = len(doc) or 1
            score = 0.0
            for t, qv in q_vec.items():
                if t not in tf:
                    continue
                freq = tf[t]
                denom = freq + k1 * (1 - b + b * dl / avgdl)
                score += idf.get(t, 0.0) * (freq * (k1 + 1) / denom) * (qv / q_norm)
            scores.append(score)
        order = np.argsort(-np.asarray(scores))[:k]
        return order.tolist()


def run_real(queries_path: Path, index_path: Path, output: Path, k: int) -> None:
    queries = read_jsonl(queries_path)
    chunks = read_jsonl(index_path)
    if not queries or not chunks:
        raise ValueError("Queries or chunks are empty.")

    corpus_tokens = [tokenize(c.get("text", "")) for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for q in queries:
            qtext = q.get("query_text") or q.get("concept_label") or q.get("concept_id", "")
            domain = q.get("domain")
            if domain:
                idxs = [i for i, c in enumerate(chunks) if c.get("domain") == domain]
                if not idxs:
                    idxs = list(range(len(chunks)))
                local_tokens = [corpus_tokens[i] for i in idxs]
                local_ids = [chunk_ids[i] for i in idxs]
                order = bm25_rank(qtext, local_tokens, k)
                ranked = [local_ids[i] for i in order]
            else:
                order = bm25_rank(qtext, corpus_tokens, k)
                ranked = [chunk_ids[i] for i in order]

            for rank, cid in enumerate(ranked, start=1):
                f.write(
                    json.dumps(
                        {"query_id": q["query_id"], "chunk_id": cid, "rank": rank, "method": "BM25"},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"BM25 run written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BM25 retrieval baseline.")
    parser.add_argument("--queries", default="data/gold/queries.jsonl")
    parser.add_argument("--index", default="data/processed/chunks.jsonl")
    parser.add_argument("--output", default=None)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else result_path("runs", "run_bm25.jsonl")
    queries_path, index_path = Path(args.queries), Path(args.index)

    if not (queries_path.exists() and index_path.exists()):
        raise SystemExit(f"Missing queries or chunk index. Refusing to write a simulated run to {out_path}.")
    run_real(queries_path, index_path, out_path, args.k)


if __name__ == "__main__":
    main()
