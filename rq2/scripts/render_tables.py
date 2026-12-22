"""Render result tables from the evaluation files."""
from __future__ import annotations

import pandas as pd

from scripts.utils import ontology_methods, result_path


def df_to_latex(
    df: pd.DataFrame,
    caption: str,
    label: str,
    group_break: int,
    star: bool = False,
) -> str:
    env = "table*" if star else "table"
    cols = " ".join(["l"] + ["c"] * (len(df.columns) - 1))
    lines = [
        f"\\begin{{{env}}}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\small",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
    ]
    lines.append(" & ".join(str(c) for c in df.columns) + " \\\\")
    lines.append("\\midrule")
    lines.append("\\multicolumn{4}{l}{\\textit{External baselines}} \\\\")
    for row_idx, (_, row) in enumerate(df.iterrows()):
        if row_idx == group_break:
            lines.append("\\midrule")
            lines.append(
                "\\multicolumn{4}{l}{\\textit{GeoKGraph ablations}} \\\\"
            )
        cells = []
        for v in row.values:
            if isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    metrics = pd.read_csv(result_path("runs", "ontology_metrics.csv"))
    method_specs = ontology_methods(main_table_only=True)
    methods = pd.DataFrame(
        [
            {
                "method": method,
                "display_name": spec["display_name"],
                "group": spec["group"],
            }
            for method, spec in method_specs.items()
        ]
    )
    df = methods.merge(metrics, on="method", how="left")
    df["method"] = df["display_name"]
    df.rename(columns={"method": "Method"}, inplace=True)

    col_order = [
        "Method",
        "Corpus_Support_Rate",
        "Redundancy_Rate",
        "Acceptance",
    ]
    display_names = {
        "Corpus_Support_Rate": "Corpus support rate",
        "Redundancy_Rate": "Redundancy rate",
    }
    df = df[[c for c in col_order if c in df.columns]]
    df = df.rename(columns=display_names)
    metric_columns = [c for c in df.columns if c != "Method"]
    df[metric_columns] = df[metric_columns].astype(object).where(
        df[metric_columns].notna(), "--"
    )

    md_df = df.copy()
    n_external = int((methods["group"] == "external").sum())
    md = "\n\n".join(
        [
            "**External baselines**\n\n"
            + md_df.iloc[:n_external].to_markdown(index=False, floatfmt=".3f"),
            "**GeoKGraph ablations**\n\n"
            + md_df.iloc[n_external:].to_markdown(index=False, floatfmt=".3f"),
        ]
    )
    (result_path("runs", "tables", "T_rq2_ontology.md")).write_text(md, encoding="utf-8")

    caption = (
        "Ontology construction results averaged across D1--D3. "
        "Higher corpus support and acceptance indicate better performance; "
        "lower redundancy is preferred. Best results are shown in bold."
    )
    tex = df_to_latex(
        df,
        caption,
        "tab:ontology_results",
        group_break=n_external,
        star=True,
    )
    (result_path("runs", "tables", "T_rq2_ontology.tex")).write_text(tex, encoding="utf-8")

    print("Rendered T_rq2_ontology.md and T_rq2_ontology.tex")


if __name__ == "__main__":
    main()
