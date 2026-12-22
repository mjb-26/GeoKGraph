"""P@10 / CER / nDCG@10 on silver gold, split by query language."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from scripts.eval_retrieval import evaluate, load_qrels, load_run
from scripts.utils import global_config

METHODS = {
    "BM25": "run_bm25.jsonl",
    "Dense": "run_dense.jsonl",
    "HybridRerank": "run_hybrid_rerank.jsonl",
    "OGRAG": "run_ograg.jsonl",
    "GeoKGraph": "run_geokgraph.jsonl",
}


def main() -> None:
    cfg = global_config()
    k = 10
    rel = cfg["retrieval"].get("relevance_threshold", 1)
    cer = cfg["retrieval"].get("cer_threshold", 2)
    rows = []
    for d in ["D1", "D2", "D3"]:
        qpath = Path(f"data/gold/{d.lower()}_gold/queries_{d}_eval.jsonl")
        queries = [json.loads(l) for l in qpath.read_text().splitlines() if l.strip()]
        by_lang: dict[str, list[str]] = defaultdict(list)
        for q in queries:
            by_lang[(q.get("lang") or "unk").lower()].append(q["query_id"])
        qrels_all = load_qrels(Path(f"data/gold/{d.lower()}_gold/retrieval_{d}_silver.jsonl"))
        for lang, qids in sorted(by_lang.items()):
            qrels = {qid: qrels_all.get(qid, {}) for qid in qids}
            for method, fname in METHODS.items():
                run = load_run(Path(f"results/runs/{d}/{fname}"))
                met = evaluate(run, qrels, k, rel, cer)
                rows.append(
                    {
                        "domain": d,
                        "lang": lang,
                        "n_queries": len(qids),
                        "method": method,
                        "P@10": round(met[f"P@{k}"], 4),
                        "R@10": round(met[f"R@{k}"], 4),
                        "CER": round(met["CER"], 4),
                        "nDCG@10": round(met[f"nDCG@{k}"], 4),
                    }
                )
                print(f"{d} {lang:<6} n={len(qids):2d} {method:<14} "
                      f"P={met[f'P@{k}']:.3f} CER={met['CER']:.3f} nDCG={met[f'nDCG@{k}']:.3f}")

    out = Path("results/runs/silver_retrieval_lang_split.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = ["# Silver retrieval by query language", "",
          "| Domain | Lang | N | Method | P@10 | R@10 | CER | nDCG@10 |",
          "|--------|------|---|--------|------|------|-----|---------|"]
    for rec in rows:
        md.append(
            f"| {rec['domain']} | {rec['lang']} | {rec['n_queries']} | {rec['method']} | "
            f"{rec['P@10']:.3f} | {rec['R@10']:.3f} | {rec['CER']:.3f} | {rec['nDCG@10']:.3f} |"
        )
    Path("results/runs/T_rq1_retrieval_lang.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
