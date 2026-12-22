"""Render result tables from the evaluation files."""
import pandas as pd

from scripts.utils import result_path


def render_baselines() -> None:
    rows = [
        ["LLM-only", "No retrieval; relies entirely on parametric knowledge."],
        ["Document RAG", "BM25 + dense retrieval over $\\mathcal{C}$; no graph structure."],
        ["Microsoft GraphRAG", "Community summaries on D1 and D3 \\cite{edge2024graphrag}."],
        ["HippoRAG 2", "PPR-based associative memory over constructed KGs \\cite{gutierrez2024hipporag}."],
        ["TripleRAG", "Triple retrieval over $\\mathcal{U}$ only; no document fusion (ablation)."],
        ["GeoKGraph", "Full pipeline (proposed method)."],
    ]
    df = pd.DataFrame(rows, columns=["Baseline", "Description"])

    md = df.to_markdown(index=False)
    (result_path("runs", "tables", "T_rq4_baselines.md")).write_text(md, encoding="utf-8")

    lines = [
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\caption{Baseline methods compared in QA experiments.}",
        "\\label{tab:qa_baselines}",
        "\\small",
        "\\begin{tabular}{lp{6.5cm}}",
        "\\toprule",
        "\\textbf{Baseline} & \\textbf{Description} \\\\",
        "\\midrule",
    ]
    for baseline, desc in rows:
        lines.append(f"{baseline} & {desc} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    tex = "\n".join(lines) + "\n"
    (result_path("runs", "tables", "T_rq4_baselines.tex")).write_text(tex, encoding="utf-8")

    print("Rendered T_rq4_baselines.md and T_rq4_baselines.tex")


def main() -> None:
    render_baselines()


if __name__ == "__main__":
    main()
