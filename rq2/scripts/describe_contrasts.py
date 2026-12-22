"""Report full minus comparator differences using the displayed RQ2 means."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
METRICS = ("Corpus_Support_Rate", "Redundancy_Rate", "Acceptance")
CONTROLS = {
    "OntoGen": "OntoGen",
    "AutoSchemaKG": "AutoSchemaKG",
    "LLM_only": "LLM-only",
    "Corpus_grounded_no_constraints": "Grounded, unconstrained",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Read and write a new experiment under results/runs")
    args = parser.parse_args()
    metrics = ROOT / ("runs" if args.run else "metrics")
    tables = (metrics if args.run else ROOT) / "tables"
    tables.mkdir(exist_ok=True, parents=True)
    with (metrics / "ontology_metrics.csv").open(encoding="utf-8", newline="") as f:
        rows = {row["method"]: row for row in csv.DictReader(f)}
    keys = METRICS if args.run else ("Acceptance",)
    lines = [
        "# Ontology quality across three domains",
        "",
        "Each entry subtracts the comparator from full GeoKGraph using the reported "
        "three-decimal unweighted means for D1–D3. These are "
        "descriptive differences.",
        "",
        "| Comparator | Support | Redundancy | Acceptance |" if args.run else "| Comparator | Acceptance |",
        "| --- | ---: | ---: | ---: |" if args.run else "| --- | ---: |",
    ]
    with (metrics / "ontology_contrasts.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["metric", "treatment", "control", "diff"])
        for method, label in CONTROLS.items():
            values = []
            for metric in keys:
                diff = round(Decimal(rows["GeoKGraph_full"][metric]), 3) - round(Decimal(rows[method][metric]), 3)
                values.append(f"{diff:+.3f}")
                writer.writerow([metric, "GeoKGraph_full", method, f"{diff:.3f}"])
            lines.append("| " + " | ".join([label, *values]) + " |")
    (tables / "T_rq2_contrasts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
