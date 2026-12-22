"""Compute RQ2 ontology quality metrics from artifact sets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from scripts.utils import ontology_methods, result_path


def load_artifacts(path: Path) -> List[Dict]:
    """Load all .jsonl artifact files under path (file or directory)."""
    artifacts: List[Dict] = []
    if path.is_dir():
        for file in sorted(path.glob("ontology_*.jsonl")):
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        artifacts.append(json.loads(line))
    elif path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    artifacts.append(json.loads(line))
    return artifacts


def evaluate(artifacts: List[Dict], supported_types: set[str]) -> Dict[str, float]:
    if not artifacts:
        return {}
    concepts = [a for a in artifacts if a.get("artifact_type") == "concept"]
    judged = [
        a
        for a in artifacts
        if a.get("artifact_type") in supported_types
        and a.get("expert_accept") is not None
    ]
    corpus_support = (
        float(np.mean([bool(a.get("support_chunks")) for a in concepts]))
        if concepts
        else np.nan
    )
    redundancy = (
        float(np.mean([a.get("redundant_with") is not None for a in concepts]))
        if concepts
        else np.nan
    )
    expert_accept = (
        float(np.mean([bool(a.get("expert_accept")) for a in judged]))
        if judged
        else np.nan
    )
    return {
        "Corpus_Support_Rate": corpus_support,
        "Redundancy_Rate": redundancy,
        "Acceptance": expert_accept,
        "n_concepts": len(concepts),
        "n_judged_artifacts": len(judged),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ontology quality.")
    parser.add_argument(
        "--artifacts",
        required=True,
        help="Directory containing ontology_*.jsonl artifact files or a single .jsonl file",
    )
    parser.add_argument("--output", default="results/runs/ontology_metrics.csv")
    parser.add_argument(
        "--per-domain-output",
        default="results/runs/per_domain_ontology.csv",
    )
    args = parser.parse_args()

    artifact_path = Path(args.artifacts)
    method_specs = ontology_methods(main_table_only=True)

    rows = []
    per_domain_rows = []
    files = [(name, artifact_path / spec["artifact_file"]) for name, spec in method_specs.items()]
    if artifact_path.is_file():
        files = [(name, artifact_path) for name, path in files if path.name == artifact_path.name]
    if not files:
        raise ValueError("Expected a configured ontology artifact file")
    for name, path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        artifacts = load_artifacts(path)
        types = set(method_specs[name]["supported_artifact_types"])
        if {a.get("domain") for a in artifacts} != {"D1", "D2", "D3"}:
            raise ValueError(f"{name} requires labeled D1, D2 and D3 artifacts")
        domains = []
        for domain in ("D1", "D2", "D3"):
            subset = [a for a in artifacts if a["domain"] == domain]
            values = evaluate(subset, types)
            if not values["n_concepts"] or values["n_judged_artifacts"] != 20:
                raise ValueError(f"{name}/{domain} requires concepts and 20 judged artifacts")
            domains.append(values)
            for metric in ("Corpus_Support_Rate", "Redundancy_Rate", "Acceptance"):
                n = values["n_judged_artifacts" if metric == "Acceptance" else "n_concepts"]
                per_domain_rows.append({
                    "method": name, "metric": metric, "domain": domain,
                    "value": values[metric], "numerator": round(values[metric] * n), "denominator": n,
                })
        row = {"method": name, "n_artifacts": len(artifacts)}
        for key in domains[0]:
            vals = [d[key] for d in domains]
            row[key] = sum(vals) if key.startswith("n_") else sum(vals) / len(vals)
        rows.append(row)

    df = pd.DataFrame(rows)
    cols = [
        "method",
        "n_artifacts",
        "n_concepts",
        "n_judged_artifacts",
        "Corpus_Support_Rate",
        "Redundancy_Rate",
        "Acceptance",
    ]
    df = df[[c for c in cols if c in df.columns]]

    out_path = result_path("runs", Path(args.output).name)
    df.to_csv(out_path, index=False)
    if per_domain_rows:
        per_domain_path = result_path("runs", Path(args.per_domain_output).name)
        pd.DataFrame(per_domain_rows).to_csv(per_domain_path, index=False)
        print(f"Per-domain ontology metrics written to {per_domain_path}")
    print(f"Ontology metrics written to {out_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
