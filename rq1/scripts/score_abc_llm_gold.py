"""Score ABC variants against dual-LLM adjudicated gold (per domain, then AVG)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from scripts.eval_abc import compute_hierarchical_f1, compute_macro_f1, compute_micro, load_abc, load_ontology_distances
from scripts.utils import domain_gold_dir, domain_processed_dir, global_config

VARIANTS = {
    "Lexical_Only": "abc_lexical_only.jsonl",
    "Semantic_Pooling": "abc_no_abc.jsonl",
    "ZeroShot_LLM": "abc_zeroshot_sample.jsonl",
    "Full_ABC": "abc_full.jsonl",
}


def gold_map(path: Path) -> dict[str, set[str]]:
    out = {}
    for r in load_abc(path):
        out[r["chunk_id"]] = set(r.get("adjudicated") or r.get("gold_concepts") or [])
    return out


def pred_map(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    return {r["chunk_id"]: set(r.get("concepts") or []) for r in load_abc(path)}


def metrics_for(preds: dict[str, set[str]], golds: dict[str, set[str]], distances, lambda_) -> dict:
    pr = [(preds.get(cid, set()), g) for cid, g in golds.items()]
    tags = [len(preds.get(cid, set())) for cid in golds]
    mp, mr, mf = compute_micro(pr)
    return {
        "Micro-P": mp,
        "Micro-R": mr,
        "Micro-F1": mf,
        "Macro-F1": compute_macro_f1(pr),
        "H-F1": compute_hierarchical_f1(pr, distances, lambda_),
        "Tags_per_chunk": float(sum(tags) / len(tags)) if tags else 0.0,
        "n_chunks": len(golds),
    }


def main() -> None:
    cfg = global_config()
    lambda_ = cfg["abc"].get("lambda_hierarchical", 0.5)
    rows = []
    for d in ["D1", "D2", "D3"]:
        gpath = domain_gold_dir(d) / f"abc_{d}_llm_adj.jsonl"
        golds = gold_map(gpath)
        distances = load_ontology_distances(domain_processed_dir(d) / f"ontology_{d}.json")
        for variant, fname in VARIANTS.items():
            preds = pred_map(Path(f"results/runs/{d}/{fname}"))
            met = metrics_for(preds, golds, distances, lambda_)
            rows.append({"domain": d, "variant": variant, **{k: round(v, 4) if isinstance(v, float) else v for k, v in met.items()}})
            print(f"{d} {variant:<18} F1={met['Micro-F1']:.3f} Macro={met['Macro-F1']:.3f} "
                  f"H-F1={met['H-F1']:.3f} n={met['n_chunks']}")

    by = defaultdict(lambda: defaultdict(list))
    for rec in rows:
        for m in ("Micro-P", "Micro-R", "Micro-F1", "Macro-F1", "H-F1", "Tags_per_chunk"):
            by[rec["variant"]][m].append(rec[m])
    avg = []
    for variant in VARIANTS:
        avg.append(
            {
                "domain": "AVG",
                "variant": variant,
                **{m: round(sum(vs) / len(vs), 4) for m, vs in by[variant].items()},
                "n_chunks": sum(r["n_chunks"] for r in rows if r["variant"] == variant),
            }
        )
        rec = avg[-1]
        print(f"AVG {variant:<18} F1={rec['Micro-F1']:.3f} Macro={rec['Macro-F1']:.3f} H-F1={rec['H-F1']:.3f}")

    out = Path("results/runs")
    fields = ["domain", "variant", "Micro-P", "Micro-R", "Micro-F1", "Macro-F1", "H-F1", "Tags_per_chunk", "n_chunks"]
    with (out / "abc_llm_gold_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows + avg)

    md = [
        "# ABC ablation vs dual-LLM adjudicated gold",
        "",
        "Gold = two LLMs keep/drop Channel A∪B candidates; dump sections empty; "
        "disagreements kept only if a surface form is mentioned. **Not expert gold.** "
        "Not Channel-A string-match gold.",
        "",
        "| Domain | Variant | Micro-P | Micro-R | Micro-F1 | Macro-F1 | H-F1 | Tags/chunk | N |",
        "|--------|---------|---------|---------|----------|----------|------|------------|---|",
    ]
    for rec in rows + avg:
        md.append(
            f"| {rec['domain']} | {rec['variant']} | {rec.get('Micro-P', 0):.3f} | "
            f"{rec.get('Micro-R', 0):.3f} | {rec['Micro-F1']:.3f} | {rec['Macro-F1']:.3f} | "
            f"{rec['H-F1']:.3f} | {rec['Tags_per_chunk']:.2f} | {rec['n_chunks']} |"
        )
    (out / "T_rq1_abc_llm_gold.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", out / "abc_llm_gold_metrics.csv")
    print("wrote", out / "T_rq1_abc_llm_gold.md")


if __name__ == "__main__":
    main()
