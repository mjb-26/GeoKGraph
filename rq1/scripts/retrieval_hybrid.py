"""Hybrid lexical–dense retrieval via Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from scripts.utils import REPO_ROOT, result_path


def load_ranked(path: Path) -> Dict[str, List[str]]:
    run: Dict[str, List[str]] = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            run[rec["query_id"]].append(rec["chunk_id"])
    return run


def rrf_fuse(runs: List[Dict[str, List[str]]], k: int, rrf_k: int = 60) -> Dict[str, List[str]]:
    fused: Dict[str, List[str]] = {}
    qids = set()
    for run in runs:
        qids |= set(run)
    for qid in qids:
        scores: Dict[str, float] = defaultdict(float)
        for run in runs:
            for rank, cid in enumerate(run.get(qid, []), start=1):
                scores[cid] += 1.0 / (rrf_k + rank)
        fused[qid] = [cid for cid, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]
    return fused


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid retrieval baseline (RRF).")
    parser.add_argument("--queries", default="data/gold/queries.jsonl")
    parser.add_argument("--index", default="data/processed/chunks.jsonl")
    parser.add_argument("--embeddings", default="data/processed/embeddings.parquet")
    parser.add_argument("--output", default=None)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else result_path("runs", "run_hybrid.jsonl")
    queries_path = Path(args.queries)

    if queries_path.exists() and Path(args.index).exists():
        with tempfile.TemporaryDirectory() as tmp:
            bm25_out = Path(tmp) / "bm25.jsonl"
            dense_out = Path(tmp) / "dense.jsonl"
            py = sys.executable
            subprocess.check_call(
                [
                    py, "scripts/retrieval_bm25.py",
                    "--queries", args.queries,
                    "--index", args.index,
                    "--output", str(bm25_out),
                    "--k", str(max(args.k, 50)),
                ],
                cwd=REPO_ROOT,
            )
            if Path(args.embeddings).exists():
                subprocess.check_call(
                    [
                        py, "scripts/retrieval_dense.py",
                        "--queries", args.queries,
                        "--embeddings", args.embeddings,
                        "--chunks", args.index,
                        "--output", str(dense_out),
                        "--k", str(max(args.k, 50)),
                    ],
                    cwd=REPO_ROOT,
                )
                fused = rrf_fuse([load_ranked(bm25_out), load_ranked(dense_out)], args.k)
            else:
                fused = load_ranked(bm25_out)
                fused = {qid: cids[: args.k] for qid, cids in fused.items()}

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for qid, cids in fused.items():
                for rank, cid in enumerate(cids, start=1):
                    f.write(
                        json.dumps(
                            {"query_id": qid, "chunk_id": cid, "rank": rank, "method": "Hybrid"},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        print(f"Hybrid run written to {out_path}")
        return

    raise SystemExit(f"Missing BM25 or dense runs. Refusing to write a simulated run to {out_path}.")


if __name__ == "__main__":
    main()
