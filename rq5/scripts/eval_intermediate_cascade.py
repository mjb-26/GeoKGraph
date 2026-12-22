"""Compute intermediate cascade metrics from staged ontology and graph files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.utils import cascade_artifacts, data_path, result_path

ALLOWED_RELATIONS = {
    "associated_with",
    "part_of",
    "located_in",
    "overlies",
    "intrudes",
    "is-a",
}


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        return [json.loads(line) for line in lines]
    obj = json.loads(text)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and "concepts" in obj:
        recs = []
        for c in obj.get("concepts", []):
            recs.append({"artifact_type": "concept", **c})
        for r in obj.get("relations", []):
            recs.append({"artifact_type": "relation", **r})
        return recs
    return [obj]


def ontology_support_rate(path: Path) -> float | None:
    recs = _load_json_or_jsonl(path)
    concepts = [
        r for r in recs if r.get("artifact_type", "concept") in {"concept", "class"}
    ]
    if not concepts:
        # Treat unlabeled records with support_chunks as concepts.
        concepts = [r for r in recs if "support_chunks" in r or "label" in r]
    if not concepts:
        return None
    supported = 0
    for rec in concepts:
        chunks = rec.get("support_chunks") or rec.get("provenance_chunks") or []
        if chunks:
            supported += 1
        elif rec.get("supported") is True:
            supported += 1
    return supported / len(concepts)


def graph_schema_compliance(path: Path) -> float | None:
    recs = _load_json_or_jsonl(path)
    relations = []
    for rec in recs:
        if "relations" in rec and isinstance(rec["relations"], list):
            relations.extend(rec["relations"])
        elif rec.get("artifact_type") == "relation" or "relation" in rec:
            relations.append(rec)
    if not relations:
        return None
    n_ok = 0
    for rel in relations:
        pred = rel.get("relation") or rel.get("type") or rel.get("predicate") or ""
        if pred in ALLOWED_RELATIONS:
            n_ok += 1
    return n_ok / len(relations)


def main() -> None:
    parser = argparse.ArgumentParser(description="Intermediate cascade metrics.")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--output", default="results/ablation/intermediate_cascade.csv")
    args = parser.parse_args()

    processed = Path(args.processed)
    rows = []
    for condition, spec in cascade_artifacts().items():
        ont_path = processed / spec["ontology"]
        graph_path = processed / spec["instance_graph"]
        rows.append(
            {
                "condition": condition,
                "ontology_file": spec["ontology"],
                "graph_file": spec["instance_graph"],
                "Ontology_support_rate": ontology_support_rate(ont_path),
                "Graph_schema_compliance": graph_schema_compliance(graph_path),
                "ontology_present": ont_path.exists(),
                "graph_present": graph_path.exists(),
            }
        )

    df = pd.DataFrame(rows)
    out = result_path("ablation", Path(args.output).name)
    df.to_csv(out, index=False)
    print(f"Intermediate cascade metrics written to {out}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
