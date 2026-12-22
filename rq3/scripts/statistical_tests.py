"""Compare paired scores and apply the Holm correction."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from scripts.domain_paths import DOMAIN_IDS, domain_result_dir, expert_gold_path
from scripts.eval_instance_real import METHOD_NAMES, MODES, f1, norm, norm_rel
from scripts.utils import result_path, set_seed

TREATMENT = "GeoKGraph_full"
METRICS = ("Entity_F1", "Type_Acc", "SVR")


def holm_correction(pvalues: np.ndarray) -> np.ndarray:
    """Apply Holm's step-down correction and restore the original order."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Expected a vector of probabilities")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    weighted = p[order] * np.arange(len(p), 0, -1)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(weighted))
    return adjusted


def paired_bootstrap_pvalue(treatment: np.ndarray, control: np.ndarray,
                            rng: np.random.Generator, iterations: int = 1000):
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)
    mask = np.isfinite(treatment) & np.isfinite(control)
    treatment, control = treatment[mask], control[mask]
    if treatment.size == 0:
        return 0.0, 1.0
    observed = float(treatment.mean() - control.mean())
    differences = treatment - control
    centered = differences - observed
    boot = np.array([rng.choice(centered, size=len(centered), replace=True).mean()
                     for _ in range(iterations)])
    pvalue = float(np.mean(np.abs(boot) >= abs(observed)))
    return observed, pvalue


def chunk_metrics(rec: dict, gold: dict) -> dict[str, float]:
    g = gold.get(rec["chunk_id"])
    if g is None:
        return {}
    pred_ents = {norm(e["mention"]): e for e in rec.get("entities", [])}
    gold_ents = {norm(e["mention"]): e for e in g.get("gold_entities", [])}
    matched = set(pred_ents) & set(gold_ents)
    tp, fp, fn = len(matched), len(pred_ents) - len(matched), len(gold_ents) - len(matched)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    type_ok = sum(1 for m in matched if pred_ents[m].get("type") == gold_ents[m].get("type"))
    prop = rec.get("proposed_relations") or []
    viol = sum(1 for x in prop if not x.get("valid"))
    return {
        "Entity_F1": f1(p, r),
        "Type_Acc": (type_ok / tp) if tp else float("nan"),
        "SVR": (viol / len(prop)) if prop else float("nan"),
    }


def load_domain_chunk_table(domain: str) -> pd.DataFrame:
    gold_path = expert_gold_path(domain)
    pred_dir = domain_result_dir(domain)
    if not gold_path.exists():
        return pd.DataFrame()
    gold = {json.loads(l)["chunk_id"]: json.loads(l)
            for l in open(gold_path, encoding="utf-8") if l.strip()}
    rows = []
    for mode in MODES:
        path = pred_dir / f"extract_{mode}.jsonl"
        if not path.exists():
            continue
        method = METHOD_NAMES[mode]
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            m = chunk_metrics(rec, gold)
            if not m:
                continue
            rows.append({"domain": domain, "chunk_id": rec["chunk_id"],
                         "method": method, **m})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = set_seed(args.seed)

    frames = [load_domain_chunk_table(d) for d in DOMAIN_IDS]
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if df.empty:
        raise SystemExit("no per-chunk scores — run eval after predictions exist")

    methods = [m for m in df["method"].unique() if m != TREATMENT]
    rows = []
    for metric in METRICS:
        # align on (domain, chunk_id)
        wide = df.pivot_table(index=["domain", "chunk_id"], columns="method",
                              values=metric, aggfunc="first")
        if TREATMENT not in wide.columns:
            continue
        pvals, temp = [], []
        for control in methods:
            if control not in wide.columns:
                continue
            treat = wide[TREATMENT].to_numpy()
            ctrl = wide[control].to_numpy()
            diff, p = paired_bootstrap_pvalue(treat, ctrl, rng, args.iterations)
            pvals.append(p)
            temp.append((control, diff, p))
        if not temp:
            continue
        corrected = holm_correction(np.array(pvals))
        for (control, diff, p), adj in zip(temp, corrected):
            rows.append({
                "metric": metric,
                "treatment": TREATMENT,
                "control": control,
                "mean_diff": round(diff, 4),
                "p_raw": round(p, 4),
                "p_holm": round(float(adj), 4),
                "significant": bool(adj < 0.05),
                "n_chunks": int(np.isfinite(wide[TREATMENT]).sum()),
            })

    out = pd.DataFrame(rows)
    path = result_path("runs", "significance_instance.csv")
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
