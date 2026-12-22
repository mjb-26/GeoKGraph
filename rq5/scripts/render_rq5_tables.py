"""Render RQ5 tables for a new evaluation."""
from __future__ import annotations

import csv

from scripts.utils import result_path


def _fmt(v, nd=2):
    if v is None or v == "":
        return "--"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _read(name: str) -> list[dict]:
    path = result_path("runs", name)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _tex(caption: str, label: str, header: list[str], rows: list[list[str]], cols: str) -> str:
    lines = [
        "\\begin{table*}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\small",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def three_scenarios() -> None:
    rows = _read("metrics_three_scenarios.csv")
    tex_rows = []
    md = ["| Scenario | n | Acc. | Multi | Faith. | Contrad.↓ | Cit. P | Coverage |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        tex_rows.append(
            [
                r.get("scenario", ""),
                r.get("n", ""),
                _fmt(r.get("Acc.")),
                _fmt(r.get("Multi")),
                _fmt(r.get("Faith.")),
                _fmt(r.get("Contrad.")),
                _fmt(r.get("Cit. P")),
                _fmt(r.get("Coverage")),
            ]
        )
        md.append(
            f"| {r.get('scenario','')} | {r.get('n','')} | {_fmt(r.get('Acc.'))} | {_fmt(r.get('Multi'))} | "
            f"{_fmt(r.get('Faith.'))} | {_fmt(r.get('Contrad.'))} | {_fmt(r.get('Cit. P'))} | {_fmt(r.get('Coverage'))} |"
        )
    tex = _tex(
        "QA scores for the available questions. "
        "S1 and S2 reuse RQ4 finals. S3 is L4 abstain on the same S1 answers; "
        "Acc./Faith./Contrad. are selective on delivered answers (Coverage is part of the result). "
        "Contrad. counts answers with at least one explicit contradiction. "
        "Abstain-as-zero Acc.\\ is in Table~\\ref{tab:rq5_l4_vs_rq4}, not this headline.",
        "tab:rq5_three_scenarios",
        ["Scenario", "n", "Acc.", "Multi", "Faith.", "Contrad.$\\downarrow$", "Cit. P", "Coverage"],
        tex_rows,
        "l r r r r r r r",
    )
    result_path("runs", "tables", "T_rq5_three_scenarios.tex").write_text(tex, encoding="utf-8")
    result_path("runs", "tables", "T_rq5_three_scenarios.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def ablation() -> None:
    rows = _read("metrics_quality_ablation.csv")
    tex_rows = []
    md = [
        "| Condition | n | Domains | Acc. | Multi | Faith. | Contrad.↓ | Cit. P | Gold-ev. hit |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        tex_rows.append(
            [
                r.get("condition", ""),
                r.get("n", ""),
                r.get("domains", ""),
                _fmt(r.get("Acc.")),
                _fmt(r.get("Multi")),
                _fmt(r.get("Faith.")),
                _fmt(r.get("Contrad.")),
                _fmt(r.get("Cit. P")),
                _fmt(r.get("gold_ev_hit")),
            ]
        )
        md.append(
            f"| {r.get('condition')} | {r.get('n')} | {r.get('domains')} | {_fmt(r.get('Acc.'))} | "
            f"{_fmt(r.get('Multi'))} | {_fmt(r.get('Faith.'))} | {_fmt(r.get('Contrad.'))} | "
            f"{_fmt(r.get('Cit. P'))} | {_fmt(r.get('gold_ev_hit'))} |"
        )
    tex = _tex(
        "Each intervention is paired with GeoKGraph on the same questions. "
        "Sample sizes and domains are shown per row. "
        "Contrad. counts answers with at least one explicit contradiction. "
        "Gold-ev.\\ hit is L1-relevant: the gold document still appears in retrieval.",
        "tab:rq5_quality_ablation",
        ["Condition", "n", "Domains", "Acc.", "Multi", "Faith.", "Contrad.$\\downarrow$", "Cit. P", "Gold-ev."],
        tex_rows,
        "l r l r r r r r r",
    )
    result_path("runs", "tables", "T_rq5_quality_ablation.tex").write_text(tex, encoding="utf-8")
    result_path("runs", "tables", "T_rq5_quality_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def l4_table() -> None:
    rows = _read("metrics_l4_vs_rq4.csv")
    tex_rows = []
    md = [
        "| Delivery | n | n_delivered | Acc. | Faith. | Contrad.↓ | Coverage | False-abstain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        tex_rows.append(
            [
                r.get("delivery", ""),
                r.get("n", ""),
                r.get("n_delivered", ""),
                _fmt(r.get("Acc.")),
                _fmt(r.get("Faith.")),
                _fmt(r.get("Contrad.")),
                _fmt(r.get("Coverage")),
                _fmt(r.get("false_abstain")),
            ]
        )
        md.append(
            f"| {r.get('delivery')} | {r.get('n')} | {r.get('n_delivered')} | {_fmt(r.get('Acc.'))} | "
            f"{_fmt(r.get('Faith.'))} | {_fmt(r.get('Contrad.'))} | {_fmt(r.get('Coverage'))} | "
            f"{_fmt(r.get('false_abstain'))} |"
        )
    tex = _tex(
        "L4 verify/abstain on the saved RQ4 answers. The selective row scores delivered answers only. "
        "The abstain-as-zero row scores refusals as Acc.\\,=0 on the same 120 IDs (the policy contrast). "
        "False-abstain is the fraction of gold-correct S1 answers withheld. "
        "S2+L4 is the control that a delivery gate without a store has nothing to check. Repair was not run.",
        "tab:rq5_l4_vs_rq4",
        [
            "Delivery",
            "n",
            "$n_\\mathrm{del}$",
            "Acc.",
            "Faith.",
            "Contrad.$\\downarrow$",
            "Coverage",
            "False-abs.",
        ],
        tex_rows,
        "l r r r r r r r",
    )
    result_path("runs", "tables", "T_rq5_l4_vs_rq4.tex").write_text(tex, encoding="utf-8")
    result_path("runs", "tables", "T_rq5_l4_vs_rq4.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def per_domain() -> None:
    rows = _read("metrics_three_scenarios_per_domain.csv")
    md = ["| Domain | Scenario | n | Acc. | Multi | Faith. | Contrad.↓ | Coverage |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    tex_rows = []
    for r in rows:
        tex_rows.append(
            [
                r.get("domain", ""),
                r.get("scenario", ""),
                r.get("n", ""),
                _fmt(r.get("Acc.")),
                _fmt(r.get("Multi")),
                _fmt(r.get("Faith.")),
                _fmt(r.get("Contrad.")),
                _fmt(r.get("Coverage")),
            ]
        )
        md.append(
            f"| {r.get('domain')} | {r.get('scenario')} | {r.get('n')} | {_fmt(r.get('Acc.'))} | "
            f"{_fmt(r.get('Multi'))} | {_fmt(r.get('Faith.'))} | {_fmt(r.get('Contrad.'))} | {_fmt(r.get('Coverage'))} |"
        )
    tex = _tex(
        "Per-domain three-scenario appendix. D2 Microsoft GraphRAG is not a row (index did not complete).",
        "tab:rq5_three_scenarios_per_domain",
        ["Domain", "Scenario", "n", "Acc.", "Multi", "Faith.", "Contrad.$\\downarrow$", "Coverage"],
        tex_rows,
        "l l r r r r r r",
    )
    result_path("runs", "tables", "T_rq5_three_scenarios_per_domain.tex").write_text(tex, encoding="utf-8")
    result_path("runs", "tables", "T_rq5_three_scenarios_per_domain.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    jobs = {
        "metrics_three_scenarios.csv": three_scenarios,
        "metrics_quality_ablation.csv": ablation,
        "metrics_l4_vs_rq4.csv": l4_table,
        "metrics_three_scenarios_per_domain.csv": per_domain,
    }
    for filename, render in jobs.items():
        if result_path("runs", filename).is_file():
            render()


if __name__ == "__main__":
    main()
