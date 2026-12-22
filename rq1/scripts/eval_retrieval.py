"""Compute precision, recall, CER and nDCG at each cutoff."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from scripts.utils import dcg, global_config, ideal_dcg, result_path


def load_run(path: Path) -> Dict[str, List[str]]:
    """Load a TREC-style run: query_id -> ordered list of chunk_ids."""
    run: Dict[str, List[str]] = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            run[rec["query_id"]].append(rec["chunk_id"])
    return run


def load_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    """Load qrels: query_id -> {chunk_id: relevance}."""
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            qrels[rec["query_id"]][rec["chunk_id"]] = int(rec["relevance"])
    return qrels


def evaluate_query(
    run_chunks: List[str],
    qrel: Dict[str, int],
    k: int,
    relevance_threshold: int = 1,
    cer_threshold: int = 2,
) -> Dict[str, float]:
    top = run_chunks[:k]
    grades = [qrel.get(cid, 0) for cid in top]

    binary = np.array([1 if g >= relevance_threshold else 0 for g in grades], dtype=float)
    precision = float(binary.mean()) if k > 0 else 0.0

    n_rel = sum(1 for r in qrel.values() if r >= relevance_threshold)
    recall = float(binary.sum() / n_rel) if n_rel > 0 else 0.0

    cer = float(np.mean([1 if g >= cer_threshold else 0 for g in grades])) if k > 0 else 0.0

    idcg = ideal_dcg(np.array(list(qrel.values()), dtype=float), k)
    ndcg = dcg(np.array(grades, dtype=float)) / idcg if idcg > 0 else 0.0

    return {
        f"P@{k}": precision,
        f"R@{k}": recall,
        "CER": cer,
        f"nDCG@{k}": ndcg,
        f"CER@{k}": cer,
    }


def evaluate(
    run: Dict[str, List[str]],
    qrels: Dict[str, Dict[str, int]],
    k: int,
    relevance_threshold: int = 1,
    cer_threshold: int = 2,
) -> Dict[str, float]:
    metrics_per_query: Dict[str, List[float]] = defaultdict(list)
    for qid in qrels:
        result = evaluate_query(
            run.get(qid, []),
            qrels[qid],
            k,
            relevance_threshold=relevance_threshold,
            cer_threshold=cer_threshold,
        )
        for metric, value in result.items():
            metrics_per_query[metric].append(value)

    return {metric: float(np.mean(values)) for metric, values in metrics_per_query.items()}


def evaluate_per_domain(
    run: Dict[str, List[str]],
    qrels: Dict[str, Dict[str, int]],
    query_domains: Dict[str, str],
    k: int,
    relevance_threshold: int = 1,
    cer_threshold: int = 2,
) -> pd.DataFrame:
    rows = []
    by_domain: Dict[str, List[str]] = defaultdict(list)
    for qid in qrels:
        by_domain[query_domains.get(qid, "UNK")].append(qid)

    for domain, qids in sorted(by_domain.items()):
        domain_qrels = {qid: qrels[qid] for qid in qids}
        metrics = evaluate(run, domain_qrels, k, relevance_threshold, cer_threshold)
        for metric, value in metrics.items():
            name = "CER" if metric.startswith("CER") else metric
            if name.startswith("CER") and name != "CER":
                continue
            rows.append({"domain": domain, "metric": name, "value": round(value, 4)})
    return pd.DataFrame(rows)


def aggregate_all_methods(k: int) -> None:
    """Evaluate all paper methods and write retrieval_metrics.csv."""
    cfg = global_config()
    methods = cfg["retrieval"]["methods"]
    gold_path = Path("data/gold/retrieval.jsonl")
    if not gold_path.exists():
        raise FileNotFoundError(
            f"Missing {gold_path}. Prepare adjudicated retrieval judgments first "
            "(see README § Data preparation)."
        )

    qrels = load_qrels(gold_path)
    query_domains: Dict[str, str] = {}
    with open(gold_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            query_domains[rec["query_id"]] = rec.get("domain", "UNK")

    rel_th = cfg["retrieval"].get("relevance_threshold", 1)
    cer_th = cfg["retrieval"].get("cer_threshold", 2)

    run_files = {
        "BM25": result_path("runs", "run_bm25.jsonl"),
        "Dense": result_path("runs", "run_dense.jsonl"),
        "HybridRerank": result_path("runs", "run_hybrid_rerank.jsonl"),
        "OGRAG": result_path("runs", "run_ograg.jsonl"),
        "GeoKGraph": result_path("runs", "run_geokgraph.jsonl"),
    }

    summary_rows = []
    per_domain_rows = []
    for method in methods:
        path = run_files[method]
        if not path.exists():
            raise FileNotFoundError(f"Missing run file for {method}: {path}")
        run = load_run(path)
        metrics = evaluate(run, qrels, k, rel_th, cer_th)
        summary_rows.append(
            {
                "method": method,
                "P@10": round(metrics.get(f"P@{k}", metrics.get("P@10", 0.0)), 4),
                "R@10": round(metrics.get(f"R@{k}", metrics.get("R@10", 0.0)), 4),
                "CER": round(metrics["CER"], 4),
                "nDCG@10": round(metrics.get(f"nDCG@{k}", metrics.get("nDCG@10", 0.0)), 4),
            }
        )
        domain_df = evaluate_per_domain(run, qrels, query_domains, k, rel_th, cer_th)
        for _, row in domain_df.iterrows():
            per_domain_rows.append(
                {
                    "method": method,
                    "metric": row["metric"],
                    "domain": row["domain"],
                    "value": row["value"],
                }
            )

    pd.DataFrame(summary_rows).to_csv(result_path("runs", "retrieval_metrics.csv"), index=False)
    pd.DataFrame(per_domain_rows).to_csv(result_path("runs", "per_domain_retrieval.csv"), index=False)
    print("Wrote results/runs/retrieval_metrics.csv and per_domain_retrieval.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval metrics.")
    parser.add_argument("--run", help="Path to run JSONL file")
    parser.add_argument("--gold", help="Path to gold qrels JSONL file")
    parser.add_argument("--k", type=int, default=10, help="Cutoff rank")
    parser.add_argument("--output", help="Optional JSON output path")
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Evaluate all paper methods and write retrieval_metrics.csv",
    )
    args = parser.parse_args()

    if args.aggregate:
        aggregate_all_methods(args.k)
        return

    if not args.run or not args.gold:
        parser.error("--run and --gold are required unless --aggregate is set")

    cfg = global_config()
    run = load_run(Path(args.run))
    qrels = load_qrels(Path(args.gold))
    metrics = evaluate(
        run,
        qrels,
        args.k,
        relevance_threshold=cfg["retrieval"].get("relevance_threshold", 1),
        cer_threshold=cfg["retrieval"].get("cer_threshold", 2),
    )

    print(json.dumps(metrics, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
