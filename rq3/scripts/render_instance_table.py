"""Render instance extraction metrics."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ORDER = ["EDC", "Unconstrained", "Full_ontology_single_prompt",
         "Ontology_sharding_only",
         "Sharding_plus_generation_constraints", "Sharding_plus_posthoc_validation",
         "GeoKGraph_full"]
DISPLAY = {
    "EDC": "EDC (external)",
    "Unconstrained": "Unconstrained extraction",
    "Full_ontology_single_prompt": "Full ontology, single prompt",
    "Ontology_sharding_only": "Ontology sharding only",
    "Sharding_plus_generation_constraints": "Sharding + generation constraints",
    "Sharding_plus_posthoc_validation": "Sharding + post-hoc validation only",
    "GeoKGraph_full": "GeoKGraph full method",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/runs/instance_metrics_mean.csv")
    ap.add_argument("--scope", default="D1--D3")
    ap.add_argument("--out", default="results/runs/tables/T_rq3_instance")
    args = ap.parse_args()

    df = pd.read_csv(args.metrics)
    df["order"] = df["Method"].map({m: i for i, m in enumerate(ORDER)})
    df = df.dropna(subset=["order"]).sort_values("order")
    df["Method"] = df["Method"].map(DISPLAY)

    caption = (
        f"Ontology-guided instance graph construction, {args.scope}. "
        "SVR measured over proposed triples before post-hoc filtering."
    )

    lines = [
        "\\begin{table}[htbp]", "\\centering",
        f"\\caption{{{caption}}}", "\\label{tab:instance_graph}", "\\small",
        "\\begin{tabular}{lccc}", "\\toprule",
        "Method & Entity F1 $\\uparrow$ & Type Acc $\\uparrow$ & SVR $\\downarrow$ \\\\",
        "\\midrule",
    ]
    md_rows = []
    for _, r in df.iterrows():
        ta = "N/A" if r["Method"] == "EDC (external)" else f"{r['Type_Acc']:.3f}"
        lines.append(f"{r['Method']} & {r['Entity_F1']:.3f} & {ta} & {r['SVR']:.3f} \\\\")
        md_rows.append(
            f"| {r['Method']} | {r['Entity_F1']:.3f} | {ta} | {r['SVR']:.3f} |"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    tex = "\n".join(lines) + "\n"
    md = (
        "**" + caption + "**\n\n"
        "| Method | Entity F1 | Type Acc | SVR |\n"
        "|---|---|---|---|\n"
        + "\n".join(md_rows) + "\n"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".tex").write_text(tex, encoding="utf-8")
    out.with_suffix(".md").write_text(md, encoding="utf-8")

    if {"SVR_post", "Retention"}.issubset(df.columns):
        supp = out.parent / "T_rq3_instance_supplementary"
        s_cap = f"Supplementary instance metrics, {args.scope}."
        s_md = (
            f"**{s_cap}**\n\n"
            "| Method | SVR_post | Retention | Relation F1 |\n"
            "|---|---|---|---|\n"
        )
        for _, r in df.iterrows():
            rf = f"{r['Relation_F1']:.3f}" if "Relation_F1" in r and pd.notna(r.get("Relation_F1")) else "—"
            s_md += f"| {r['Method']} | {r['SVR_post']:.3f} | {r['Retention']:.2f} | {rf} |\n"
        supp.with_suffix(".md").write_text(s_md, encoding="utf-8")
        print(f"-> {supp}.md")

    print(tex)
    print(f"-> {out}.tex / .md")


if __name__ == "__main__":
    main()
