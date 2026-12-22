"""Compare paired scores and apply the Holm correction."""
from __future__ import annotations

import argparse
from typing import List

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


def compare_to_full(
    df: pd.DataFrame,
    full_label: str,
    label_col: str,
    rng: np.random.Generator,
    iterations: int = 1000,
) -> pd.DataFrame:
    rows = []
    metrics = sorted(df["metric"].unique())
    variants = [v for v in df[label_col].unique() if v != full_label]
    for metric in metrics:
        metric_df = df[df["metric"] == metric]
        full_vals = metric_df[metric_df[label_col] == full_label]["value"].values
        pvals = []
        temp = []
        for variant in variants:
            variant_vals = metric_df[metric_df[label_col] == variant]["value"].values
            diff, p = paired_bootstrap_pvalue(full_vals, variant_vals, rng, iterations)
            pvals.append(p)
            temp.append((variant, diff, p))
        corrected = holm_correction(np.array(pvals))
        for (variant, diff, p), adj_p in zip(temp, corrected):
            rows.append(
                {
                    "metric": metric,
                    "full": full_label,
                    "variant": variant,
                    "diff": round(diff, 4),
                    "pvalue": round(p, 4),
                    "pvalue_holm": round(adj_p, 4),
                    "significant_05": adj_p < 0.05,
                }
            )
    return pd.DataFrame(rows)


def test_superadditivity(
    cascade_df: pd.DataFrame, rng: np.random.Generator, iterations: int = 1000
) -> pd.DataFrame:
    """Test whether full-cascade decline exceeds sum of individual declines."""
    full_label = "Full_GeoKGraph"
    metrics = sorted(
        set(cascade_df["metric"].unique())
        & {
            "QA_faithfulness",
            "Multi_hop",
            "Contradiction",
            "Citation_P",
            "Graph_schema_compliance",
        }
    )

    rows = []
    for metric in metrics:
        metric_df = cascade_df[cascade_df["metric"] == metric]
        full_vals = metric_df[metric_df["condition"] == full_label]["value"].values
        l1_vals = metric_df[metric_df["condition"] == "Degraded_L1_corpus_only"]["value"].values
        l2_vals = metric_df[metric_df["condition"] == "Degraded_L2_ontology_only"]["value"].values
        l3_vals = metric_df[metric_df["condition"] == "Degraded_L3_graph_only"]["value"].values
        full_cascade_vals = metric_df[
            metric_df["condition"] == "Degraded_L1_L2_L3_full_cascade"
        ]["value"].values
        if min(map(len, [full_vals, l1_vals, l2_vals, l3_vals, full_cascade_vals])) == 0:
            continue

        sign = -1.0 if metric == "Contradiction" else 1.0
        d_l1 = sign * (full_vals.mean() - l1_vals.mean())
        d_l2 = sign * (full_vals.mean() - l2_vals.mean())
        d_l3 = sign * (full_vals.mean() - l3_vals.mean())
        d_sum = d_l1 + d_l2 + d_l3
        d_full = sign * (full_vals.mean() - full_cascade_vals.mean())

        observed = d_full - d_sum
        n = len(full_vals)
        diffs = sign * (
            (full_vals - full_cascade_vals)
            - (full_vals - l1_vals)
            - (full_vals - l2_vals)
            - (full_vals - l3_vals)
        )
        centered = diffs - observed
        boot_means = []
        for _ in range(iterations):
            sample = rng.choice(centered, size=n, replace=True)
            boot_means.append(sample.mean())
        boot_means = np.array(boot_means)
        pvalue = float(np.mean(boot_means >= observed))

        rows.append(
            {
                "metric": metric,
                "d_l1": round(d_l1, 4),
                "d_l2": round(d_l2, 4),
                "d_l3": round(d_l3, 4),
                "d_sum_individual": round(d_sum, 4),
                "d_full_cascade": round(d_full, 4),
                "superadditive_excess": round(observed, 4),
                "pvalue_superadditive": round(pvalue, 4),
                "significant_05": pvalue < 0.05,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Significance tests for RQ5.")
    parser.add_argument(
        "--component", default="results/ablation/per_domain_component.csv"
    )
    parser.add_argument("--cascade", default="results/ablation/per_domain_cascade.csv")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = set_seed(args.seed)

    comp_df = pd.read_csv(args.component)
    comp_results = compare_to_full(
        comp_df,
        full_label="Full_GeoKGraph",
        label_col="variant",
        rng=rng,
        iterations=args.iterations,
    )
    comp_path = result_path("ablation", "significance_component.csv")
    comp_results.to_csv(comp_path, index=False)
    print(f"Component ablation significance: {comp_path}")

    cascade_df = pd.read_csv(args.cascade)
    cascade_results = compare_to_full(
        cascade_df,
        full_label="Full_GeoKGraph",
        label_col="condition",
        rng=rng,
        iterations=args.iterations,
    )
    cascade_path = result_path("ablation", "significance_cascade.csv")
    cascade_results.to_csv(cascade_path, index=False)
    print(f"Cascade significance: {cascade_path}")

    super_df = test_superadditivity(cascade_df, rng, args.iterations)
    super_path = result_path("ablation", "superadditive_test.csv")
    super_df.to_csv(super_path, index=False)
    print(f"Superadditivity test: {super_path}")


if __name__ == "__main__":
    main()
