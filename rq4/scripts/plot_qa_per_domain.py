"""Plot measured scores from the RQ4 domain table. D2 GraphRAG was unavailable."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "runs" / "figures"

METHODS = [
    "Document RAG",
    "HippoRAG 2",
    "MS GraphRAG",
    "TripleRAG",
    "GeoKGraph",
]
COLS = ["Fact.", "Multi", "Comp.", "Synth.", "Faith.", "Cit. P"]

def load_scores():
    methods = ("rag", "hipporag", "ms_graphrag", "triplerag", "geokgraph")
    source = ROOT / "results/runs/metrics_final_per_domain.csv"
    with source.open(encoding="utf-8", newline="") as handle:
        rows = {(r["domain"], r["method"]): r for r in csv.DictReader(handle)}
    data = {}
    for domain in ("D1", "D2", "D3"):
        data[domain] = []
        for method in methods:
            if (domain, method) == ("D2", "ms_graphrag"):
                data[domain].append([None] * len(COLS))
                continue
            row = rows[domain, method]
            data[domain].append([float(row[k]) if row[k] else None for k in COLS])
    return data


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.titlesize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def plot() -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6), sharey=True)
    norm = Normalize(vmin=0.0, vmax=1.0)
    cmap = plt.get_cmap("YlGnBu")
    data = load_scores()
    domains = list(data)

    for ax, domain in zip(axes, domains):
        grid = np.array(
            [[np.nan if v is None else v for v in row] for row in data[domain]],
            dtype=float,
        )
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title(f"Domain {domain[-1]}")
        ax.set_xticks(range(len(COLS)))
        ax.set_xticklabels(COLS)
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels(METHODS)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(COLS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(METHODS), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)

        for c in range(grid.shape[1]):
            col = grid[:, c]
            if np.all(np.isnan(col)):
                continue
            best = np.nanmax(col)
            winners = np.where(np.isclose(col, best, atol=1e-9))[0]
            for r in winners:
                ax.add_patch(
                    Rectangle(
                        (c - 0.5, r - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="black",
                        linewidth=1.6,
                        zorder=3,
                    )
                )
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                v = data[domain][r][c]
                label = "--" if v is None else f"{v:.2f}"
                color = "white" if v is not None and v >= 0.72 else "black"
                ax.text(c, r, label, ha="center", va="center", color=color, fontsize=8, zorder=4)

    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes,
        fraction=0.02,
        pad=0.02,
    )
    cbar.set_label("Score")
    fig.suptitle("Per-domain QA scores (outlined = highest score, -- = unavailable)", fontsize=13, y=1.02)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "qa_per_domain_heatmap_faceted.pdf")
    fig.savefig(OUT / "qa_per_domain_heatmap_faceted.png")
    plt.close(fig)
    print(f"wrote {OUT / 'qa_per_domain_heatmap_faceted.pdf'} and .png")


if __name__ == "__main__":
    plot()
