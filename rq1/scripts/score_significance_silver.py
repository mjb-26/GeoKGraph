"""Paired bootstrap on per-query silver metrics (n=134), Holm-corrected."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from scripts.eval_retrieval import evaluate_query, load_qrels, load_run
from scripts.statistical_tests import holm_correction, paired_bootstrap_pvalue
from scripts.utils import global_config, set_seed

METHODS = {
    "BM25": "run_bm25.jsonl",
    "Dense": "run_dense.jsonl",
    "HybridRerank": "run_hybrid_rerank.jsonl",
    "OGRAG": "run_ograg.jsonl",
    "GeoKGraph": "run_geokgraph.jsonl",
}
CONTROLS = ["HybridRerank", "OGRAG", "BM25", "Dense"]
METRIC_KEYS = ("P@10", "CER", "nDCG@10")


def per_query_vectors() -> dict[str, dict[str, np.ndarray]]:
    cfg = global_config()
    k = 10
    rel = cfg["retrieval"].get("relevance_threshold", 1)
    cer = cfg["retrieval"].get("cer_threshold", 2)
    qids_order: list[tuple[str, str]] = []
    for d in ["D1", "D2", "D3"]:
        qrels = load_qrels(Path(f"data/gold/{d.lower()}_gold/retrieval_{d}_silver.jsonl"))
        for qid in sorted(qrels):
            qids_order.append((d, qid))
    out = {m: {met: [] for met in METRIC_KEYS} for m in METHODS}
    runs = {}
    qrels_all = {}
    for d in ["D1", "D2", "D3"]:
        qrels_all[d] = load_qrels(Path(f"data/gold/{d.lower()}_gold/retrieval_{d}_silver.jsonl"))
        runs[d] = {m: load_run(Path(f"results/runs/{d}/{fn}")) for m, fn in METHODS.items()}
    for d, qid in qids_order:
        qrel = qrels_all[d].get(qid, {})
        for m in METHODS:
            met = evaluate_query(runs[d][m].get(qid, []), qrel, k, rel, cer)
            out[m]["P@10"].append(met["P@10"])
            out[m]["CER"].append(met["CER"])
            out[m]["nDCG@10"].append(met["nDCG@10"])
    return {m: {k: np.array(vs, dtype=float) for k, vs in mets.items()} for m, mets in out.items()}


def main() -> None:
    rng = set_seed(2026)
    vecs = per_query_vectors()
    n = len(vecs["GeoKGraph"]["P@10"])
    rows = []
    for metric in METRIC_KEYS:
        pvals = []
        temp = []
        treat = vecs["GeoKGraph"][metric]
        for control in CONTROLS:
            diff, p = paired_bootstrap_pvalue(treat, vecs[control][metric], rng, 2000)
            pvals.append(p)
            temp.append((control, diff, p, treat.mean(), vecs[control][metric].mean()))
        adj = holm_correction(np.array(pvals))
        for (control, diff, raw_p, tmean, cmean), ap in zip(temp, adj):
            rows.append(
                {
                    "metric": metric,
                    "n_queries": n,
                    "treatment": "GeoKGraph",
                    "control": control,
                    "treatment_mean": round(float(tmean), 4),
                    "control_mean": round(float(cmean), 4),
                    "diff": round(float(diff), 4),
                    "pvalue": round(float(raw_p), 4),
                    "pvalue_holm": round(float(ap), 4),
                    "significant_05": bool(ap < 0.05),
                }
            )
            print(f"{metric:<8} GG vs {control:<14} diff={diff:+.3f} p={raw_p:.3f} holm={ap:.3f} sig={ap<0.05}")

    out = Path("results/runs/significance_silver.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, "n=", n)


if __name__ == "__main__":
    main()
