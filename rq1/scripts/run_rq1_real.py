"""Evaluate retrieval and ABC annotations for the active domain."""
from __future__ import annotations

import subprocess
import sys

from scripts.utils import REPO_ROOT


REQUIRED = [
    "data/processed/chunks.jsonl",
    "data/processed/ontology.json",
    "data/gold/queries.jsonl",
    "data/gold/retrieval.jsonl",
    "data/gold/abc.jsonl",
]


def _run(cmd: list[str]) -> None:
    print("\n>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=REPO_ROOT)


def main() -> int:
    missing = [p for p in REQUIRED if not (REPO_ROOT / p).exists()]
    if missing:
        print("Missing required files for the real experiment:")
        for p in missing:
            print(f"  - {p}")
        print("\nActivate the domain and supply the missing inputs listed above.")
        return 1

    py = sys.executable
    print("[1/8] Freeze snapshot")
    _run([py, "scripts/freeze_snapshot.py"])

    print("[2/8] Dataset statistics")
    _run([py, "scripts/collect_dataset_stats.py"])

    print("[3/8] ABC Channels A and B (OG-RAG grounding / GeoKGraph gate)")
    _run([
        py, "scripts/abc_channel_a.py",
        "--chunks", "data/processed/chunks.jsonl",
        "--dictionary", "data/processed/concept_dictionary.json",
        "--output", "results/runs/abc_channel_a.jsonl",
    ])
    _run([
        py, "scripts/abc_channel_b.py",
        "--chunks", "data/processed/chunks.jsonl",
        "--embeddings", "data/processed/embeddings.parquet",
        "--ontology", "data/processed/ontology.json",
        "--output", "results/runs/abc_channel_b.jsonl",
    ])

    print("[4/8] Retrieval runs (paper methods + internal Hybrid)")
    _run([
        py, "scripts/retrieval_bm25.py",
        "--queries", "data/gold/queries.jsonl",
        "--index", "data/processed/chunks.jsonl",
        "--output", "results/runs/run_bm25.jsonl",
        "--k", "50",
    ])
    _run([
        py, "scripts/retrieval_dense.py",
        "--queries", "data/gold/queries.jsonl",
        "--embeddings", "data/processed/embeddings.parquet",
        "--output", "results/runs/run_dense.jsonl",
        "--k", "50",
    ])
    _run([
        py, "scripts/retrieval_hybrid.py",
        "--queries", "data/gold/queries.jsonl",
        "--index", "data/processed/chunks.jsonl",
        "--embeddings", "data/processed/embeddings.parquet",
        "--output", "results/runs/run_hybrid.jsonl",
        "--k", "50",
    ])
    hybrid_rerank_cmd = [
        py, "scripts/retrieval_hybrid_rerank.py",
        "--queries", "data/gold/queries.jsonl",
        "--index", "data/processed/chunks.jsonl",
        "--embeddings", "data/processed/embeddings.parquet",
        "--output", "results/runs/run_hybrid_rerank.jsonl",
        "--k", "50",
    ]
    geokgraph_cmd = [
        py, "scripts/retrieval_geokgraph.py",
        "--queries", "data/gold/queries.jsonl",
        "--ontology", "data/processed/ontology.json",
        "--chunks", "data/processed/chunks.jsonl",
        "--embeddings", "data/processed/embeddings.parquet",
        "--output", "results/runs/run_geokgraph.jsonl",
        "--k", "50",
    ]
    hybrid_rerank_cmd.append("--require-reranker")
    geokgraph_cmd.append("--require-reranker")
    _run(hybrid_rerank_cmd)
    _run([
        py, "scripts/retrieval_ograg.py",
        "--queries", "data/gold/queries.jsonl",
        "--ontology", "data/processed/ontology.json",
        "--chunks", "data/processed/chunks.jsonl",
        "--channel-a", "results/runs/abc_channel_a.jsonl",
        "--channel-b", "results/runs/abc_channel_b.jsonl",
        "--hybrid-run", "results/runs/run_hybrid.jsonl",
        "--embeddings", "data/processed/embeddings.parquet",
        "--output", "results/runs/run_ograg.jsonl",
        "--k", "50",
    ])

    print("[5/8] Remaining ABC variants (Full ABC before GeoKGraph)")
    _run([
        py, "scripts/abc_lexical_only.py",
        "--channel_a", "results/runs/abc_channel_a.jsonl",
        "--output", "results/runs/abc_lexical_only.jsonl",
    ])
    _run([
        py, "scripts/abc_no_abc.py",
        "--channel_a", "results/runs/abc_channel_a.jsonl",
        "--channel_b", "results/runs/abc_channel_b.jsonl",
        "--output", "results/runs/abc_no_abc.jsonl",
    ])
    _run([
        py, "scripts/abc_zeroshot_llm.py",
        "--chunks", "data/processed/chunks.jsonl",
        "--ontology", "data/processed/ontology.json",
        "--output", "results/runs/abc_zeroshot_llm.jsonl",
    ])
    _run([
        py, "scripts/abc_channel_c.py",
        "--channel_a", "results/runs/abc_channel_a.jsonl",
        "--channel_b", "results/runs/abc_channel_b.jsonl",
        "--output", "results/runs/abc_full.jsonl",
        "--backend", "rule",
    ])
    _run(geokgraph_cmd)

    print("[6/8] Evaluate retrieval")
    _run([py, "scripts/eval_retrieval.py", "--aggregate", "--k", "10"])

    print("[7/8] Evaluate ABC")
    _run([py, "scripts/eval_abc.py", "--aggregate"])

    print("[8/8] Significance tests + render tables")
    _run([py, "scripts/statistical_tests.py"])
    _run([py, "scripts/render_tables.py"])

    print("\nRun outputs:")
    print("  results/runs/tables/T_dataset_core.tex      → tab:dataset_stats")
    print("  results/runs/tables/T_rq1_retrieval.tex     → tab:retrieval_results")
    print("  results/runs/tables/T_rq1_abc.tex           → tab:abc_ablation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
