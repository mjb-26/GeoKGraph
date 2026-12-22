"""Compare paired scores and apply the Holm correction."""
from __future__ import annotations

import argparse
from typing import List

import numpy as np
import pandas as pd

from scripts.utils import qa_methods, result_path, set_seed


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
) -> tuple[float, float]:
    treatment = np.asarray(treatment)
    control = np.asarray(control)
    assert treatment.shape == control.shape
    if treatment.size == 0 or control.size == 0:
        return 0.0, 1.0
    observed = treatment.mean() - control.mean()
    n = len(treatment)
    differences = treatment - control
    centered = differences - observed
    boot_means = []
    for _ in range(iterations):
        sample = rng.choice(centered, size=n, replace=True)
        boot_means.append(sample.mean())
    boot_means = np.array(boot_means)
    pvalue = float(np.mean(np.abs(boot_means) >= np.abs(observed)))
    return observed, pvalue


def compare_methods(
    df: pd.DataFrame,
    treatment_method: str,
    control_methods: List[str],
    rng: np.random.Generator,
    iterations: int = 1000,
) -> pd.DataFrame:
    rows = []
    metrics = sorted(df["metric"].unique())
    for metric in metrics:
        metric_df = df[df["metric"] == metric]
        treatment_vals = metric_df[metric_df["method"] == treatment_method]["value"].values

        pvals = []
        temp = []
        for control in control_methods:
            control_vals = metric_df[metric_df["method"] == control]["value"].values
            diff, p = paired_bootstrap_pvalue(treatment_vals, control_vals, rng, iterations)
            pvals.append(p)
            temp.append((control, diff, p))

        corrected = holm_correction(np.array(pvals))
        for (control, diff, p), adj_p in zip(temp, corrected):
            rows.append(
                {
                    "metric": metric,
                    "treatment": treatment_method,
                    "control": control,
                    "diff": round(diff, 4),
                    "pvalue": round(p, 4),
                    "pvalue_holm": round(adj_p, 4),
                    "significant_05": adj_p < 0.05,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Significance tests for RQ4.")
    parser.add_argument("--qa", default="results/runs/per_domain_qa.csv")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = set_seed(args.seed)
    df = pd.read_csv(args.qa)
    method_specs = qa_methods()
    control_methods = [m for m in method_specs if m != "GeoKGraph"]
    results = compare_methods(
        df,
        treatment_method="GeoKGraph",
        control_methods=control_methods,
        rng=rng,
        iterations=args.iterations,
    )
    out_path = result_path("runs", "significance_qa.csv")
    results.to_csv(out_path, index=False)
    print(f"QA significance results: {out_path}")


if __name__ == "__main__":
    main()
