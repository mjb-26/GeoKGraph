"""Render result tables from the evaluation files."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.utils import result_path


def _read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(result_path("runs", name), keep_default_na=False)


def df_to_latex(
    df: pd.DataFrame,
    caption: str,
    label: str,
    star: bool = False,
) -> str:
    """Return a clean LaTeX table string (booktabs style)."""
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
    for _, row in df.iterrows():
        cells = []
        for v in row.values:
            if v == "" or (isinstance(v, float) and pd.isna(v)):
                cells.append("")
            elif isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"])
    return "\n".join(lines) + "\n"


def render_dataset_tables() -> None:
    core = _read_csv("T_dataset_core.csv")
    aux = _read_csv("T_dataset_aux.csv")

    (result_path("runs", "tables", "T_dataset_core.md")).write_text(core.to_markdown(index=False), encoding="utf-8")
    (result_path("runs", "tables", "T_dataset_aux.md")).write_text(aux.to_markdown(index=False), encoding="utf-8")

    (result_path("runs", "tables", "T_dataset_core.tex")).write_text(
        df_to_latex(
            core,
            "Dataset statistics per domain.",
            "tab:dataset_stats",
            star=True,
        ),
        encoding="utf-8",
    )
    (result_path("runs", "tables", "T_dataset_aux.tex")).write_text(
        df_to_latex(aux, "Auxiliary dataset statistics.", "tab:dataset-aux"),
        encoding="utf-8",
    )


def render_rq1_tables() -> None:
    retrieval = _read_csv("retrieval_metrics.csv")
    abc = _read_csv("abc_metrics.csv")

    retrieval_labels = {
        "BM25": "BM25",
        "Dense": "Dense (BGE-M3)",
        "HybridRerank": "HybridRerank",
        "OGRAG": "OG-RAG",
        "GeoKGraph": "GeoKGraph (ours)",
    }
    retrieval = retrieval.copy()
    retrieval["method"] = retrieval["method"].map(lambda m: retrieval_labels.get(m, m))
    col_map = {"method": "Method", "P@10": "P@10", "R@10": "R@10", "CER": "CER", "nDCG@10": "nDCG@10"}
    retrieval = retrieval.rename(columns=col_map)
    retrieval = retrieval[[c for c in ["Method", "P@10", "R@10", "CER", "nDCG@10"] if c in retrieval.columns]]

    abc_labels = {
        "Lexical_Only": "Lexical-only (A)",
        "Semantic_Pooling": "Semantic pooling (A∪B)",
        "ZeroShot_LLM": "Zero-shot LLM tagging",
        "Full_ABC": "Full ABC (A+B+C)",
        "No_ABC": "Semantic pooling (No ABC)",
        "Channel_A_B_no_adj": "Semantic pooling (No ABC)",
        "Channel_A_B_C": "Full ABC (lexical + semantic + adjudication)",
    }
    abc = abc.copy()
    abc["variant"] = abc["variant"].map(lambda v: abc_labels.get(v, v))
    abc = abc.rename(columns={"variant": "Method"})
    abc = abc[[c for c in ["Method", "Micro-F1", "Macro-F1", "H-F1"] if c in abc.columns]]

    (result_path("runs", "tables", "T_rq1_retrieval.md")).write_text(
        retrieval.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8"
    )
    (result_path("runs", "tables", "T_rq1_abc.md")).write_text(
        abc.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8"
    )

    (result_path("runs", "tables", "T_rq1_retrieval.tex")).write_text(
        df_to_latex(
            retrieval,
            "Protocol G: ontology-supported evidence retrieval averaged across D1--D3 at $k{=}10$.",
            "tab:retrieval_results",
            star=True,
        ),
        encoding="utf-8",
    )
    (result_path("runs", "tables", "T_rq1_abc.tex")).write_text(
        df_to_latex(
            abc,
            "ABC annotation ablation averaged across D1--D3 ($n{=}120$).",
            "tab:abc_ablation",
            star=True,
        ),
        encoding="utf-8",
    )


def main() -> None:
    render_dataset_tables()
    render_rq1_tables()
    print("Rendered tables in results/runs/tables/")


if __name__ == "__main__":
    main()
