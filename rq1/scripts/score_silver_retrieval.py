"""Score all Phase C/E runs against silver retrieval gold."""
from __future__ import annotations

import csv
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

LABELS = {
    "BM25": "BM25 (lexical)",
    "Dense": "Dense (BGE-M3)",
    "HybridRerank": "HybridRerank (RRF + BGE-reranker)",
    "OGRAG": r"OG-RAG (A$\cup$B + Hybrid back-fill)",
    "GeoKGraph": "GeoKGraph (ABC gate + same reranker)",
}


def main() -> None:
    cfg = global_config()
    k = 10
    rel = cfg["retrieval"].get("relevance_threshold", 1)
    cer = cfg["retrieval"].get("cer_threshold", 2)
    rows = []
    print(f"{'domain':<6} {'method':<14} {'P@10':>7} {'R@10':>7} {'CER':>7} {'nDCG@10':>8}  notes")
    for d in ["D1", "D2", "D3"]:
        qrels = load_qrels(Path(f"data/gold/{d.lower()}_gold/retrieval_{d}_silver.jsonl"))
        gold_q = set(qrels)
        for method, fname in METHODS.items():
            path = Path(f"results/runs/{d}/{fname}")
            run = load_run(path)
            missing = sorted(gold_q - set(run))
            n_q = len(run)
            n_rows = sum(len(v) for v in run.values())
            short = sum(1 for qid in gold_q if len(run.get(qid, [])) < k)
            met = evaluate(run, qrels, k, rel, cer)
            p, r, c, n = met[f"P@{k}"], met[f"R@{k}"], met["CER"], met[f"nDCG@{k}"]
            note = ""
            if missing:
                note = f"missing {len(missing)} queries"
            elif short:
                note = f"{short} queries have <{k} ranks"
            print(f"{d:<6} {method:<14} {p:7.3f} {r:7.3f} {c:7.3f} {n:8.3f}  {note}")
            rows.append(
                {
                    "domain": d,
                    "method": method,
                    "P@10": round(p, 4),
                    "R@10": round(r, 4),
                    "CER": round(c, 4),
                    "nDCG@10": round(n, 4),
                    "run_queries": n_q,
                    "run_rows": n_rows,
                    "gold_queries": len(gold_q),
                    "missing_queries": len(missing),
                    "queries_lt_k": short,
                }
            )

    out_dir = Path("results/runs")
    csv_path = out_dir / "silver_retrieval_metrics.csv"
    fields = [
        "domain", "method", "P@10", "R@10", "CER", "nDCG@10",
        "run_queries", "run_rows", "gold_queries", "missing_queries", "queries_lt_k",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    by_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in rows:
        for m in ("P@10", "R@10", "CER", "nDCG@10"):
            by_method[rec["method"]][m].append(rec[m])
    avg_rows = []
    print(f"\n{'AVG':<6} {'method':<14} {'P@10':>7} {'R@10':>7} {'CER':>7} {'nDCG@10':>8}")
    for method in METHODS:
        avg = {m: sum(vs) / len(vs) for m, vs in by_method[method].items()}
        print(
            f"{'D1-3':<6} {method:<14} {avg['P@10']:7.3f} {avg['R@10']:7.3f} "
            f"{avg['CER']:7.3f} {avg['nDCG@10']:8.3f}"
        )
        avg_rows.append({"domain": "AVG", "method": method, **{m: round(v, 4) for m, v in avg.items()}})

    avg_path = out_dir / "silver_retrieval_metrics_avg.csv"
    with avg_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "method", "P@10", "R@10", "CER", "nDCG@10"])
        w.writeheader()
        w.writerows(avg_rows)

    md = [
        "# RQ1 retrieval vs silver gold (k=10)",
        "",
        "Silver gold = label/alias mention in chunk; grade 2 unless references/preamble (grade 1).",
        "Not expert-graded. Dense is disadvantaged because gold is lexical.",
        "GeoKGraph used local BGE-reranker-v2-m3. N: D1=34, D2=50, D3=50.",
        "",
        "## Per domain",
        "",
        "| Domain | Method | P@10 | R@10 | CER | nDCG@10 |",
        "|--------|--------|------|------|-----|---------|",
    ]
    for rec in rows:
        md.append(
            f"| {rec['domain']} | {rec['method']} | {rec['P@10']:.3f} | {rec['R@10']:.3f} | "
            f"{rec['CER']:.3f} | {rec['nDCG@10']:.3f} |"
        )
    md += [
        "",
        "## Unweighted mean over D1–D3",
        "",
        "| Method | P@10 | R@10 | CER | nDCG@10 |",
        "|--------|------|------|-----|---------|",
    ]
    for rec in avg_rows:
        md.append(
            f"| {rec['method']} | {rec['P@10']:.3f} | {rec['R@10']:.3f} | "
            f"{rec['CER']:.3f} | {rec['nDCG@10']:.3f} |"
        )
    md_path = out_dir / "T_rq1_retrieval_silver.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Ontology-guided retrieval vs \emph{silver} mention gold "
        r"(unweighted mean over D1--D3, $k=10$). "
        r"Relevant $=$ grade $\geq 1$; CER $=$ grade $\geq 2$ (non-boilerplate mention). "
        r"Not expert-adjudicated.}",
        r"\label{tab:retrieval_results_silver}",
        r"\small",
        r"\begin{tabular}{l c c c c}",
        r"\toprule",
        r"Method & P@10 & R@10 & CER & nDCG@10 \\",
        r"\midrule",
    ]
    for rec in avg_rows:
        tex_lines.append(
            f"{LABELS[rec['method']]} & {rec['P@10']:.3f} & {rec['R@10']:.3f} & "
            f"{rec['CER']:.3f} & {rec['nDCG@10']:.3f} \\\\"
        )
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    tex_path = out_dir / "T_rq1_retrieval_silver.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print("wrote", csv_path)
    print("wrote", avg_path)
    print("wrote", md_path)
    print("wrote", tex_path)


if __name__ == "__main__":
    main()
