#!/usr/bin/env python3
"""Run retrieval and reranking for a selected domain."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from scripts.activate_domain import activate
from scripts.utils import REPO_ROOT


def _run(cmd: list[str]) -> None:
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=REPO_ROOT)


def run_phase_c(domain: str) -> None:
    domain = domain.upper()
    activate(domain)

    out = REPO_ROOT / "results" / "runs" / domain
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    k = "50"

    queries = "data/gold/queries.jsonl"
    chunks = "data/processed/chunks.jsonl"
    embeddings = "data/processed/embeddings.parquet"
    ontology = "data/processed/ontology.json"
    dictionary = "data/processed/concept_dictionary.json"

    print(f"\n===== Phase C  {domain}  → {out} =====", flush=True)

    _run([
        py, "scripts/abc_channel_a.py",
        "--chunks", chunks,
        "--dictionary", dictionary,
        "--output", str(out / "abc_channel_a.jsonl"),
    ])
    _run([
        py, "scripts/abc_channel_b.py",
        "--chunks", chunks,
        "--embeddings", embeddings,
        "--ontology", ontology,
        "--output", str(out / "abc_channel_b.jsonl"),
    ])
    _run([
        py, "scripts/retrieval_bm25.py",
        "--queries", queries,
        "--index", chunks,
        "--output", str(out / "run_bm25.jsonl"),
        "--k", k,
    ])
    _run([
        py, "scripts/retrieval_dense.py",
        "--queries", queries,
        "--embeddings", embeddings,
        "--chunks", chunks,
        "--output", str(out / "run_dense.jsonl"),
        "--k", k,
    ])
    _run([
        py, "scripts/retrieval_hybrid.py",
        "--queries", queries,
        "--index", chunks,
        "--embeddings", embeddings,
        "--output", str(out / "run_hybrid.jsonl"),
        "--k", k,
    ])
    _run([
        py, "scripts/retrieval_hybrid_rerank.py",
        "--queries", queries,
        "--index", chunks,
        "--embeddings", embeddings,
        "--output", str(out / "run_hybrid_rerank.jsonl"),
        "--k", k,
        "--require-reranker",
    ])
    _run([
        py, "scripts/retrieval_ograg.py",
        "--queries", queries,
        "--ontology", ontology,
        "--chunks", chunks,
        "--channel-a", str(out / "abc_channel_a.jsonl"),
        "--channel-b", str(out / "abc_channel_b.jsonl"),
        "--hybrid-run", str(out / "run_hybrid.jsonl"),
        "--embeddings", embeddings,
        "--output", str(out / "run_ograg.jsonl"),
        "--k", k,
    ])
    print(f"\nPhase C {domain} complete → {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=["D1", "D2", "D3", "d1", "d2", "d3"])
    args = parser.parse_args()
    run_phase_c(args.domain)


if __name__ == "__main__":
    main()
