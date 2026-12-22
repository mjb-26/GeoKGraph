"""Compare paired scores and apply the Holm correction."""
from __future__ import annotations

import argparse
from typing import List, Tuple

import numpy as np
import pandas as pd

from scripts.utils import result_path, set_seed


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


def paired_bootstrap_pvalue(
    treatment: np.ndarray,
    control: np.ndarray,
    rng: np.random.Generator,
    iterations: int = 1000,
) -> Tuple[float, float]:
    """Two-sided paired bootstrap p-value for difference in means."""
    treatment = np.asarray(treatment)
    control = np.asarray(control)
    assert treatment.shape == control.shape
    observed = treatment.mean() - control.mean()
    n = len(treatment)
    differences = treatment - control
    extreme = 0
    signs_pool = np.array([-1.0, 1.0])
    for _ in range(iterations):
        signs = rng.choice(signs_pool, size=n)
        if abs(float((signs * differences).mean())) >= abs(float(observed)):
            extreme += 1
    pvalue = float(extreme / iterations)
    return float(observed), pvalue


def compare_methods(
    df: pd.DataFrame,
    baseline_col: str,
    metric_col: str,
    value_col: str,
    treatment_method: str,
    control_methods: List[str],
    rng: np.random.Generator,
    iterations: int = 1000,
) -> pd.DataFrame:
    rows = []
    metrics = sorted(df[metric_col].unique())
    for metric in metrics:
        metric_df = df[(df[metric_col] == metric) & df["domain"].isin(["D1", "D2", "D3"])]
        paired = metric_df.pivot(index="domain", columns=baseline_col, values=value_col)
        if treatment_method not in paired:
            continue
        pvals = []
        temp = []
        for control in control_methods:
            if control not in paired:
                continue
            pair = paired[[treatment_method, control]].dropna()
            if len(pair) != 3:
                continue
            treatment_vals = pair[treatment_method].to_numpy()
            control_vals = pair[control].to_numpy()
            diff, p = paired_bootstrap_pvalue(treatment_vals, control_vals, rng, iterations)
            pvals.append(p)
            temp.append((control, diff, p))

        if not pvals:
            continue
        corrected = holm_correction(np.array(pvals))
        for (control, diff, raw_p), adj_p in zip(temp, corrected):
            rows.append(
                {
                    "metric": metric,
                    "treatment": treatment_method,
                    "control": control,
                    "diff": round(diff, 4),
                    "pvalue": round(raw_p, 4),
                    "pvalue_holm": round(float(adj_p), 4),
                    "significant_05": bool(adj_p < 0.05),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Significance tests for RQ1.")
    parser.add_argument("--retrieval", default="results/runs/per_domain_retrieval.csv")
    parser.add_argument("--abc", default="results/runs/per_domain_abc.csv")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = set_seed(args.seed)

    ret = pd.read_csv(args.retrieval)
    scored_domains = []
    if "domain" in ret.columns:
        scored_domains = sorted(set(ret["domain"]) - {"AVG"})
    if len(scored_domains) < 3:
        print(
            "Skipping retrieval tests because paired domain records are missing."
        )
    else:
        control_methods = [m for m in ret["method"].unique() if m != "GeoKGraph"]
        ret_results = compare_methods(
            ret,
            baseline_col="method",
            metric_col="metric",
            value_col="value",
            treatment_method="GeoKGraph",
            control_methods=control_methods,
            rng=rng,
            iterations=args.iterations,
        )
        ret_path = result_path("runs", "significance_retrieval.csv")
        ret_results.to_csv(ret_path, index=False)
        print(f"Retrieval significance results: {ret_path}")

    abc = pd.read_csv(args.abc)
    if "domain" not in abc or not {"D1", "D2", "D3"}.issubset(abc["domain"]):
        print("Skipping ABC tests because paired domain records are missing.")
        return
    treatment = "Full_ABC" if "Full_ABC" in set(abc["variant"]) else "Channel_A_B_C"
    control_variants = [v for v in abc["variant"].unique() if v != treatment]
    abc_results = compare_methods(
        abc,
        baseline_col="variant",
        metric_col="metric",
        value_col="value",
        treatment_method=treatment,
        control_methods=control_variants,
        rng=rng,
        iterations=args.iterations,
    )
    abc_path = result_path("runs", "significance_abc.csv")
    abc_results.to_csv(abc_path, index=False)
    print(f"ABC significance results: {abc_path}")


if __name__ == "__main__":
    main()
