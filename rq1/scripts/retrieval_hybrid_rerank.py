"""Rerank hybrid candidates with the shared cross-encoder."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.rerank_cross_encoder import load_reranker, rerank_candidates
from scripts.utils import REPO_ROOT, global_config, read_jsonl, result_path


def run_real(
    queries_path: Path,
    index_path: Path,
    embeddings_path: Path,
    output: Path,
    k: int,
    rerank_depth: int,
    require_reranker: bool,
) -> None:
    cfg = global_config()
    model_name = cfg["retrieval"].get("reranker_model", "BAAI/bge-reranker-v2-m3")

    queries = read_jsonl(queries_path)
    chunks = read_jsonl(index_path)
    if not queries or not chunks:
        raise ValueError("Queries or chunks are empty.")
    text_by_id = {c["chunk_id"]: c.get("text", "") for c in chunks}

    with tempfile.TemporaryDirectory() as tmp:
        hybrid_out = Path(tmp) / "hybrid.jsonl"
        subprocess.check_call(
            [
                sys.executable, "scripts/retrieval_hybrid.py",
                "--queries", str(queries_path),
                "--index", str(index_path),
                "--embeddings", str(embeddings_path),
                "--output", str(hybrid_out),
                "--k", str(max(rerank_depth, k)),
            ],
            cwd=REPO_ROOT,
        )
        candidates = read_jsonl(hybrid_out)

    by_query = {}
    for rec in candidates:
        by_query.setdefault(rec["query_id"], []).append(rec["chunk_id"])

    reranker = load_reranker(model_name, require=require_reranker)

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for q in queries:
            qid = q["query_id"]
            cand = by_query.get(qid, [])[:rerank_depth]
            qtext = q.get("query_text") or q.get("concept_label") or q.get("concept_id", "")
            ranked = rerank_candidates(qtext, cand, text_by_id, rerank_depth, reranker)
            for rank, cid in enumerate(ranked[:k], start=1):
                f.write(
                    json.dumps(
                        {
                            "query_id": qid,
                            "chunk_id": cid,
                            "rank": rank,
                            "method": "HybridRerank",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"Hybrid+reranker run written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid lexical-dense + shared cross-encoder reranker.")
    parser.add_argument("--queries", default="data/gold/queries.jsonl")
    parser.add_argument("--index", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings.parquet")
    parser.add_argument("--output", default=None)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rerank-depth", type=int, default=None)
    parser.add_argument(
        "--require-reranker",
        action="store_true",
        help="Fail if FlagEmbedding / the reranker checkpoint cannot be loaded.",
    )
    args = parser.parse_args()

    cfg = global_config()
    rerank_depth = args.rerank_depth or cfg["retrieval"].get("rerank_depth", 50)
    out_path = Path(args.output) if args.output else result_path("runs", "run_hybrid_rerank.jsonl")
    queries_path, index_path = Path(args.queries), Path(args.index)

    if not (queries_path.exists() and index_path.exists()):
        raise SystemExit(f"Missing queries or chunk index. Refusing to write a simulated run to {out_path}.")
    run_real(
        queries_path,
        index_path,
        Path(args.embeddings),
        out_path,
        args.k,
        rerank_depth,
        args.require_reranker,
    )


if __name__ == "__main__":
    main()
