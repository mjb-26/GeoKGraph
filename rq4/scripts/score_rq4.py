#!/usr/bin/env python3
"""Score answers against frozen references. Microsoft GraphRAG covers D1 and D3."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from scripts.domain_paths import ALL_TABLE_METHODS, parse_domains, prediction_path
from scripts.llm_helper import chat, load_paper_env
from scripts.utils import REPO_ROOT

RESULTS_DIR = REPO_ROOT / "results" / "runs"
TABLES_DIR = REPO_ROOT / "results" / "runs" / "tables"
GOLD_DIR = REPO_ROOT / "data" / "gold" / "qa"

METHOD_ALIASES = {
    "triple_rag": "triplerag",
    "semantic": "geokgraph",
}
LABEL = {
    "llm_only": "LLM-only",
    "rag": "Document RAG",
    "hipporag": "HippoRAG 2",
    "ms_graphrag": "Microsoft GraphRAG",
    "triplerag": "TripleRAG",
    "geokgraph": "GeoKGraph",
}
TYPE_TO_COL = {
    "factual": "Fact.",
    "multi_hop": "Multi",
    "comparative": "Comp.",
    "synthesis": "Synth.",
}

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark_scoring import evaluate, validate_batch


from scripts.domain_paths import chunks_path


def canonicalize(method: str) -> str:
    return METHOD_ALIASES.get(method, method)


def load_gold(domains: list[str]) -> dict:
    gold = {}
    for domain in domains:
        path = GOLD_DIR / f"{domain}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["question_id"] in gold or rec["domain"] != domain:
                raise ValueError("Duplicate question or incorrect benchmark domain")
            gold[rec["question_id"]] = rec
    return gold


def mean(vals):
    return sum(vals) / len(vals) if vals else None


METRIC_KEYS = ("accuracy", "faithfulness", "citation_precision")


def aggregate(recs: list[dict]) -> dict:
    row = {}
    for t, col in TYPE_TO_COL.items():
        vals = [r["accuracy"] for r in recs if r["question_type"] == t and r["accuracy"] is not None]
        row[col] = mean(vals)
    row["Faith."] = mean([r["faithfulness"] for r in recs if r["faithfulness"] is not None])
    row["Cit. P"] = mean([r["citation_precision"] for r in recs if r["citation_precision"] is not None])
    row["Lat. (s)"] = mean([r["latency_s"] for r in recs if r["latency_s"] is not None])
    return row


def unweighted_domain_mean(
    per_domain: dict[str, dict[str, list[dict]]], method: str, domains: list[str]
) -> tuple[dict | None, int, int]:
    """Mean of per-domain aggregates (not a pool of unequal n)."""
    aggs = []
    n_q = 0
    for domain in domains:
        recs = per_domain[domain][method]
        if not recs:
            continue
        aggs.append(aggregate(recs))
        n_q += len(recs)
    if not aggs:
        return None, 0, 0
    row = {}
    for key in aggs[0]:
        row[key] = mean([a[key] for a in aggs if a[key] is not None])
    return row, n_q, len(aggs)


def holm_correction(pvalues: list[float]) -> list[float]:
    """Apply Holm's step-down correction and restore the original order."""
    if any(not 0 <= p <= 1 for p in pvalues):
        raise ValueError("Expected probabilities between zero and one")
    n = len(pvalues)
    adjusted = [0.0] * n
    running = 0.0
    for rank, i in enumerate(sorted(range(n), key=pvalues.__getitem__)):
        running = max(running, (n - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def paired_bootstrap(
    treatment: list[float], control: list[float], rng: np.random.Generator, iterations: int = 1000
) -> tuple[float, float]:
    t = np.asarray(treatment, dtype=float)
    c = np.asarray(control, dtype=float)
    if t.size == 0 or t.shape != c.shape:
        return 0.0, 1.0
    observed = float(t.mean() - c.mean())
    centered = (t - c) - observed
    boots = np.array([rng.choice(centered, size=len(centered), replace=True).mean() for _ in range(iterations)])
    pvalue = float(np.mean(np.abs(boots) >= abs(observed)))
    return observed, pvalue


def write_holm(all_scores: dict[str, list[dict]], methods: list[str], path: Path) -> None:
    """GeoKGraph vs each other method, paired on shared question_id."""
    rng = np.random.default_rng(2026)
    geo = {r["question_id"]: r for r in all_scores.get("geokgraph") or []}
    controls = [m for m in methods if m != "geokgraph" and all_scores.get(m)]
    rows = []
    for metric in METRIC_KEYS:
        raw = []
        for control in controls:
            other = {r["question_id"]: r for r in all_scores[control]}
            ids = sorted(set(geo) & set(other))
            tvals, cvals = [], []
            for qid in ids:
                tv, cv = geo[qid].get(metric), other[qid].get(metric)
                if tv is None or cv is None:
                    continue
                tvals.append(float(tv))
                cvals.append(float(cv))
            diff, p = paired_bootstrap(tvals, cvals, rng)
            raw.append((control, metric, diff, p, len(tvals)))
        adj = holm_correction([p for *_, p, _n in raw]) if raw else []
        for (control, metric, diff, p, n), holm_p in zip(raw, adj):
            rows.append(
                {
                    "metric": metric,
                    "treatment": "geokgraph",
                    "control": control,
                    "n": n,
                    "diff": round(diff, 4),
                    "pvalue": round(p, 4),
                    "pvalue_holm": round(holm_p, 4),
                    "significant_05": holm_p < 0.05,
                    "note": "D1+D3 only" if control == "ms_graphrag" else "D1+D2+D3",
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Holm -> {path}")


def write_tex(rows: list[dict], caption: str, label: str, path: Path) -> None:
    fmt = lambda v, nd=2: ("--" if v is None else f"{v:.{nd}f}")
    tex = [
        "\\begin{table*}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Fact.} & \\textbf{Multi} & \\textbf{Comp.} & "
        "\\textbf{Synth.} & \\textbf{Faith.} & \\textbf{Cit. P} & \\textbf{Lat. (s)} \\\\",
        "\\midrule",
    ]
    for row in rows:
        tex.append(
            f"{LABEL.get(row['method'], row['method'])} & "
            f"{fmt(row['Fact.'])} & {fmt(row['Multi'])} & {fmt(row['Comp.'])} & "
            f"{fmt(row['Synth.'])} & {fmt(row['Faith.'])} & {fmt(row['Cit. P'])} & "
            f"{fmt(row['Lat. (s)'], 1)} \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(tex) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--domains", default="D1,D2,D3")
    ap.add_argument("--methods", default=",".join(ALL_TABLE_METHODS))
    args = ap.parse_args()

    load_paper_env()
    domains = parse_domains(args.domains)
    methods = [canonicalize(m.strip()) for m in args.methods.split(",") if m.strip()]
    gold = load_gold(domains)
    print(f"Gold set: {len(gold)} questions across {domains}")

    all_scores: dict[str, list[dict]] = {m: [] for m in methods}
    per_domain: dict[str, dict[str, list[dict]]] = {d: {m: [] for m in methods} for d in domains}

    for domain in domains:
        for method in methods:
            if domain == "D2" and method == "ms_graphrag":
                continue  # No completed index for this domain.
            pred_path = prediction_path(domain, method, args.tag)
            with pred_path.open(encoding="utf-8") as source:
                preds = [json.loads(line) for line in source if line.strip()]
            expected = {qid for qid, g in gold.items() if g["domain"] == domain}
            validate_batch(preds, expected)
            score_path = RESULTS_DIR / f"scores_{domain}_{method}_{args.tag}.jsonl"
            score_path.parent.mkdir(parents=True, exist_ok=True)
            recs = []
            for p in preds:
                qid = p["question_id"]
                g = gold[qid]
                assessment = evaluate(p, g, chunks_path(domain), chat)
                recs.append({
                    "question_id": qid, "domain": domain, "method": method,
                    "question_type": g["question_type"], "latency_s": p.get("latency_s"),
                    **assessment,
                })
                time.sleep(0.5)
            validate_batch(recs, expected, scored=True)
            tmp = score_path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
            tmp.replace(score_path)
            all_scores[method].extend(recs)
            per_domain[domain][method] = recs

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["method", "Fact.", "Multi", "Comp.", "Synth.", "Faith.", "Cit. P", "Lat. (s)"]

    mean_rows = []
    for method in methods:
        row, n_q, n_dom = unweighted_domain_mean(per_domain, method, domains)
        if row is None:
            continue
        row = {"method": method, "n_questions": n_q, "n_domains": n_dom, **row}
        mean_rows.append(row)

    csv_path = RESULTS_DIR / f"metrics_{args.tag}.csv"
    mean_fields = ["method", "n_questions", "n_domains"] + cols[1:]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=mean_fields)
        w.writeheader()
        w.writerows(mean_rows)

    write_tex(
        mean_rows,
        "QA performance by question type. Unweighted domain mean; LLM-judged with gold atomic claims. "
        "Microsoft GraphRAG is D1+D3 only (D2 index did not complete). "
        "Other methods cover D1--D3.",
        "tab:qa_results",
        TABLES_DIR / f"T_rq4_qa_{args.tag}.tex",
    )

    domain_rows = []
    for domain in domains:
        for method in methods:
            recs = per_domain[domain][method]
            if not recs:
                continue
            domain_rows.append({"domain": domain, "method": method, **aggregate(recs)})
    domain_csv = RESULTS_DIR / f"metrics_{args.tag}_per_domain.csv"
    with domain_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["domain"] + cols)
        w.writeheader()
        w.writerows(domain_rows)
    write_tex(
        [{"method": f"{r['domain']} {r['method']}", **{k: r[k] for k in cols[1:]}} for r in domain_rows],
        "QA performance by domain (appendix). D2 Microsoft GraphRAG is omitted "
        "(full-corpus index failed at entity/relation summarization).",
        "tab:qa_results_per_domain",
        TABLES_DIR / f"T_rq4_qa_per_domain_{args.tag}.tex",
    )

    holm_path = RESULTS_DIR / f"significance_qa_{args.tag}.csv"
    write_holm(all_scores, methods, holm_path)

    print(f"\nMetrics -> {csv_path}")
    print(f"Per-domain -> {domain_csv}")
    print("=== Unweighted domain mean ===")
    fmt = lambda v: ("--" if v is None else f"{v:.2f}")
    for row in mean_rows:
        extra = f" n_q={row.get('n_questions')} n_dom={row.get('n_domains')}"
        print(
            extra
            + " | ".join(
                f"{k}={fmt(v) if isinstance(v, float) or v is None else v}"
                for k, v in row.items()
                if k not in ("n_questions", "n_domains")
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
