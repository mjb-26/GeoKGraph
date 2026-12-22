"""Summarize previously scored records. Use score_rq4.py for the benchmark judge."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from scripts.utils import method_key_from_filename, qa_methods, result_path


def load_jsonl_dir(path: Path) -> List[Dict]:
    records = []
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
    else:
        files = [path]
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def evaluate(records: List[Dict]) -> Dict[str, float | None]:
    if not records:
        return {}
    type_groups: Dict[str, List[float]] = defaultdict(list)
    faith = []
    cite = []
    latency = []
    for rec in records:
        qtype = rec.get("question_type", "factual")
        acc = float(rec.get("accuracy", 0.0))
        type_groups[qtype].append(acc)
        if rec.get("faithfulness") is not None:
            faith.append(float(rec["faithfulness"]))
        if rec.get("citation_precision") is not None:
            cite.append(float(rec["citation_precision"]))
        latency.append(float(rec.get("latency_s", 0.0)))

    metrics = {}
    for qtype in ["factual", "multi-hop", "comparative", "synthesis"]:
        key = qtype.replace("-", "_").capitalize()
        metrics[key] = float(np.mean(type_groups.get(qtype, [0.0])))
    metrics["Faithfulness"] = float(np.mean(faith)) if faith else None
    metrics["Citation_P"] = float(np.mean(cite)) if cite else None
    metrics["Latency_s"] = float(np.mean(latency))
    return metrics


def evaluate_by_domain(records: List[Dict]) -> pd.DataFrame:
    """Return long-form per-domain metrics for significance testing."""
    metrics = ["Factual", "Multi_hop", "Comparative", "Synthesis", "Faithfulness", "Citation_P", "Latency_s"]
    key_map = {"factual": "Factual", "multi-hop": "Multi_hop", "comparative": "Comparative", "synthesis": "Synthesis"}
    rows = []
    for domain in sorted({r.get("domain", "") for r in records}):
        domain_recs = [r for r in records if r.get("domain") == domain]
        type_groups: Dict[str, List[float]] = defaultdict(list)
        faith, cite, lat = [], [], []
        for rec in domain_recs:
            qtype = rec.get("question_type", "factual")
            type_groups[qtype].append(float(rec.get("accuracy", 0.0)))
            if rec.get("faithfulness") is not None:
                faith.append(float(rec["faithfulness"]))
            if rec.get("citation_precision") is not None:
                cite.append(float(rec["citation_precision"]))
            lat.append(float(rec.get("latency_s", 0.0)))
        for metric in metrics:
            if metric == "Latency_s":
                value = float(np.mean(lat))
            elif metric == "Faithfulness":
                value = float(np.mean(faith)) if faith else None
            elif metric == "Citation_P":
                value = float(np.mean(cite)) if cite else None
            else:
                qtype = next(k for k, v in key_map.items() if v == metric)
                value = float(np.mean(type_groups.get(qtype, [0.0])))
            rows.append({"domain": domain, "metric": metric, "value": value})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate QA accuracy.")
    parser.add_argument("--gold", default="data/gold/qa")
    parser.add_argument("--predictions", default="results/runs")
    parser.add_argument("--output", default="results/runs/qa_metrics_from_predictions.csv")
    parser.add_argument("--per-domain-output", default="results/runs/per_domain_qa.csv")
    args = parser.parse_args(argv)

    gold_records = load_jsonl_dir(Path(args.gold))
    gold_by_id = {r["question_id"]: r for r in gold_records}

    method_specs = qa_methods()
    pred_dir = Path(args.predictions)
    rows = []
    per_domain_frames = []
    for method_file in sorted(pred_dir.glob("qa_*.jsonl")):
        method_key = method_key_from_filename(method_file.name)
        if method_key is None:
            continue
        pred_records = load_jsonl_dir(method_file)
        # Enrich predictions with gold question_type if missing and verify match.
        for rec in pred_records:
            qid = rec.get("question_id")
            if qid and qid in gold_by_id and "question_type" not in rec:
                rec["question_type"] = gold_by_id[qid].get("question_type", "factual")
            if qid in gold_by_id:
                rec["domain"] = gold_by_id[qid]["domain"]
        if method_key == "ms_graphrag":
            pred_records = [r for r in pred_records if r.get("domain") in {"D1", "D3"}]
            if not pred_records:
                continue
        metrics = evaluate(pred_records)
        metrics["method"] = method_key
        rows.append(metrics)

        domain_df = evaluate_by_domain(pred_records)
        domain_df["method"] = method_key
        per_domain_frames.append(domain_df)

    df = pd.DataFrame(rows)
    cols = ["method", "Factual", "Multi_hop", "Comparative", "Synthesis", "Faithfulness", "Citation_P", "Latency_s"]
    df = df[[c for c in cols if c in df.columns]]

    out_path = result_path("runs", Path(args.output).name)
    df.to_csv(out_path, index=False)
    print(f"QA metrics written to {out_path}")

    if per_domain_frames:
        per_domain = pd.concat(per_domain_frames, ignore_index=True)
        per_domain = per_domain[["method", "metric", "domain", "value"]]
        per_domain_path = result_path("runs", Path(args.per_domain_output).name)
        per_domain.to_csv(per_domain_path, index=False)
        print(f"Per-domain QA metrics written to {per_domain_path}")


if __name__ == "__main__":
    main()
