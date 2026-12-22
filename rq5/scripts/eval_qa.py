"""Summarize cascade records previously judged against the RQ4 benchmark."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from scripts.utils import cascade_artifacts, result_path


def load_jsonl(path: Path) -> List[Dict]:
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
    multi = []
    faith = []
    cite = []
    contradictions = []
    for rec in records:
        qtype = rec.get("question_type", "factual")
        acc = float(rec.get("accuracy", rec.get("multi_hop", 0.0)))
        if qtype in {"multi-hop", "multi_hop"}:
            multi.append(acc)
        support = rec.get("faithfulness", rec.get("QA_faithfulness"))
        if support is not None:
            faith.append(float(support))
        precision = rec.get("citation_precision", rec.get("Citation_P"))
        if precision is not None:
            cite.append(float(precision))
        if rec.get("contradiction") is not None:
            contradictions.append(float(rec["contradiction"]))
    return {
        "QA_faithfulness": float(np.mean(faith)) if faith else None,
        "Multi_hop": float(np.mean(multi)) if multi else 0.0,
        "Contradiction": float(np.mean(contradictions)) if contradictions else None,
        "Citation_P": float(np.mean(cite)) if cite else None,
    }


def evaluate_by_domain(records: List[Dict]) -> pd.DataFrame:
    rows = []
    metrics = ["QA_faithfulness", "Multi_hop", "Contradiction", "Citation_P"]
    for domain in sorted({r.get("domain", "") for r in records}):
        domain_recs = [r for r in records if r.get("domain") == domain]
        values = evaluate(domain_recs)
        for metric in metrics:
            rows.append({"domain": domain, "metric": metric, "value": values.get(metric)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate RQ5 cascade QA predictions.")
    parser.add_argument("--gold", default="../rq4/data/gold/qa")
    parser.add_argument("--predictions", default="results/ablation")
    parser.add_argument("--output", default="results/ablation/cascade_from_predictions.csv")
    parser.add_argument("--per-domain-output", default="results/ablation/per_domain_cascade.csv")
    args = parser.parse_args(argv)

    gold_dir = Path(args.gold)
    gold = load_jsonl(gold_dir) if gold_dir.exists() else []
    gold_by_id = {r["question_id"]: r for r in gold if "question_id" in r}

    artifacts = cascade_artifacts()
    pred_dir = Path(args.predictions)
    rows = []
    per_domain_frames = []
    for condition, spec in artifacts.items():
        pred_file = pred_dir / spec["prediction_file"]
        if not pred_file.exists():
            continue
        records = load_jsonl(pred_file)
        for rec in records:
            qid = rec.get("question_id")
            if qid and qid in gold_by_id and "question_type" not in rec:
                rec["question_type"] = gold_by_id[qid].get("question_type", "factual")
        metrics = evaluate(records)
        metrics["condition"] = condition
        rows.append(metrics)
        domain_df = evaluate_by_domain(records)
        domain_df["condition"] = condition
        per_domain_frames.append(domain_df)

    if not rows:
        print("No cascade prediction files found. Run QA per condition first.")
        return

    df = pd.DataFrame(rows)
    cols = ["condition", "QA_faithfulness", "Multi_hop", "Contradiction", "Citation_P"]
    df = df[[c for c in cols if c in df.columns]]
    out_path = result_path("ablation", Path(args.output).name)
    df.to_csv(out_path, index=False)
    print(f"Cascade QA metrics written to {out_path}")

    if per_domain_frames:
        per_domain = pd.concat(per_domain_frames, ignore_index=True)
        per_domain = per_domain[["condition", "metric", "domain", "value"]]
        per_path = result_path("ablation", Path(args.per_domain_output).name)
        per_domain.to_csv(per_path, index=False)
        print(f"Per-domain cascade QA metrics written to {per_path}")


if __name__ == "__main__":
    main()
