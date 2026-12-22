"""TREC-style pooling for retrieval gold judgments."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

DEFAULT_RUNS = [
    "results/runs/run_bm25.jsonl",
    "results/runs/run_dense.jsonl",
    "results/runs/run_hybrid_rerank.jsonl",
    "results/runs/run_ograg.jsonl",
    "results/runs/run_geokgraph.jsonl",
]


def load_run(path: Path, depth: int) -> Dict[str, List[str]]:
    run: Dict[str, List[str]] = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            qid = rec["query_id"]
            if len(run[qid]) < depth:
                run[qid].append(rec["chunk_id"])
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Pool retrieval runs for expert judgment.")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=DEFAULT_RUNS,
        help="Run JSONL files to pool (default: five paper methods)",
    )
    parser.add_argument("--queries", required=True, help="Queries JSONL")
    parser.add_argument(
        "--depth",
        type=int,
        default=20,
        help="Pool depth per method (expert depth-cut; default 20)",
    )
    parser.add_argument("--output", default="data/gold/retrieval_pool.jsonl")
    args = parser.parse_args()

    queries = {}
    with open(args.queries, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            queries[rec["query_id"]] = rec

    pooled: Dict[str, Set[str]] = defaultdict(set)
    method_hits: Dict[str, Dict[str, List[str]]] = {}
    for run_path in args.runs:
        method = Path(run_path).stem.replace("run_", "")
        run = load_run(Path(run_path), args.depth)
        method_hits[method] = run
        for qid, chunks in run.items():
            pooled[qid].update(chunks)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_pairs = 0
    with open(out, "w", encoding="utf-8") as f:
        for qid in sorted(pooled.keys()):
            q = queries.get(qid, {"query_id": qid, "domain": "UNK", "concept_id": ""})
            for chunk_id in sorted(pooled[qid]):
                sources = [m for m, run in method_hits.items() if chunk_id in run.get(qid, [])]
                rec = {
                    "query_id": qid,
                    "domain": q.get("domain"),
                    "concept_id": q.get("concept_id"),
                    "concept_label": q.get("concept_label", q.get("query_text", "")),
                    "chunk_id": chunk_id,
                    "retrieved_by": sources,
                    "relevance": None,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_pairs += 1

    print(f"Wrote {n_pairs} pooled query–chunk pairs to {out}")
    print("Experts must fill the 'relevance' field (0–3) and save as data/gold/retrieval.jsonl")


if __name__ == "__main__":
    main()
