from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata


ALGORITHMS = ["DE", "PSO", "CMA-ES"]
METRICS = ["best_f", "n_evaluations", "runtime_seconds"]
COMPARISONS = list(combinations(ALGORITHMS, 2))


def load_results(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {
        "scenario", "algorithm", "run", "seed",
        "best_f", "n_evaluations", "runtime_seconds",
        "best_x", "max_evaluations",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if len(df) != 279:
        raise ValueError(f"Expected 279 rows, found {len(df)}")

    if df.duplicated(["scenario", "algorithm", "run"]).any():
        raise ValueError("Duplicate scenario/algorithm/run keys found.")

    expected_scenarios = {
        "initial_response", "evening_pressure", "northern_outage"
    }
    if set(df["scenario"]) != expected_scenarios:
        raise ValueError("Unexpected or missing scenarios.")

    for scenario in sorted(expected_scenarios):
        subset = df[df["scenario"] == scenario]

        for algorithm in ALGORITHMS:
            group = subset[subset["algorithm"] == algorithm]

            if len(group) != 31:
                raise ValueError(
                    f"{scenario}/{algorithm}: expected 31 runs, got {len(group)}"
                )

            if set(group["run"]) != set(range(1, 32)):
                raise ValueError(
                    f"{scenario}/{algorithm}: run IDs must be 1..31"
                )

        seed_sets = [
            set(
                subset.loc[subset["algorithm"] == algorithm, ["run", "seed"]]
                .itertuples(index=False, name=None)
            )
            for algorithm in ALGORITHMS
        ]
        if not (seed_sets[0] == seed_sets[1] == seed_sets[2]):
            raise ValueError(f"Seed pairing mismatch in {scenario}.")

    for metric in METRICS:
        df[metric] = pd.to_numeric(df[metric], errors="raise")
        if not np.isfinite(df[metric]).all():
            raise ValueError(f"Non-finite values in {metric}.")

    return df


def holm_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running_max = 0.0

    for rank, index in enumerate(order):
        candidate = (len(p) - rank) * p[index]
        running_max = max(running_max, candidate)
        adjusted[index] = min(running_max, 1.0)

    return adjusted.tolist()


def paired_rank_biserial(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nonzero = differences != 0

    if not np.any(nonzero):
        return 0.0, 0.0, 0.0

    ranks = rankdata(np.abs(differences[nonzero]), method="average")
    nonzero_differences = differences[nonzero]

    w_plus = float(ranks[nonzero_differences > 0].sum())
    w_minus = float(ranks[nonzero_differences < 0].sum())
    denominator = w_plus + w_minus

    effect = (w_plus - w_minus) / denominator if denominator else 0.0
    return effect, w_plus, w_minus


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    records = []

    for (scenario, algorithm), group in df.groupby(
        ["scenario", "algorithm"], sort=True
    ):
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            records.append({
                "scenario": scenario,
                "algorithm": algorithm,
                "metric": metric,
                "n": len(values),
                "mean": np.mean(values),
                "std": np.std(values, ddof=1),
                "median": np.median(values),
                "q1": np.percentile(values, 25),
                "q3": np.percentile(values, 75),
                "min": np.min(values),
                "max": np.max(values),
            })

    return pd.DataFrame(records)


def paired_tests(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    omnibus_records = []
    pairwise_records = []

    for scenario in sorted(df["scenario"].unique()):
        scenario_df = df[df["scenario"] == scenario]

        for metric in METRICS:
            wide = scenario_df.pivot(
                index="run", columns="algorithm", values=metric
            ).sort_index()

            samples = [wide[a].to_numpy(dtype=float) for a in ALGORITHMS]

            if all(np.array_equal(samples[0], x) for x in samples[1:]):
                friedman_stat, friedman_p = 0.0, 1.0
            else:
                result = stats.friedmanchisquare(*samples)
                friedman_stat = float(result.statistic)
                friedman_p = float(result.pvalue)

            omnibus_records.append({
                "scenario": scenario,
                "metric": metric,
                "test": "Friedman",
                "statistic": friedman_stat,
                "p_raw": friedman_p,
                "n_blocks": len(wide),
            })

            for first, second in COMPARISONS:
                a = wide[first].to_numpy(dtype=float)
                b = wide[second].to_numpy(dtype=float)
                differences = a - b

                if np.all(differences == 0):
                    w_stat, p_raw = 0.0, 1.0
                else:
                    result = stats.wilcoxon(
                        a, b, alternative="two-sided", method="auto"
                    )
                    w_stat = float(result.statistic)
                    p_raw = float(result.pvalue)

                effect, w_plus, w_minus = paired_rank_biserial(a, b)

                pairwise_records.append({
                    "scenario": scenario,
                    "metric": metric,
                    "algorithm_a": first,
                    "algorithm_b": second,
                    "n_pairs": len(a),
                    "mean_difference_a_minus_b": float(np.mean(differences)),
                    "median_difference_a_minus_b": float(np.median(differences)),
                    "wilcoxon_statistic": w_stat,
                    "w_plus": w_plus,
                    "w_minus": w_minus,
                    "rank_biserial": effect,
                    "p_raw": p_raw,
                })

    pairwise = pd.DataFrame(pairwise_records)

    # Holm correction across all nine pairwise tests within each metric.
    pairwise["p_holm_within_metric"] = np.nan
    pairwise["significant_holm_0.05"] = False

    for metric in METRICS:
        mask = pairwise["metric"] == metric
        adjusted = holm_adjust(pairwise.loc[mask, "p_raw"].tolist())
        pairwise.loc[mask, "p_holm_within_metric"] = adjusted
        pairwise.loc[mask, "significant_holm_0.05"] = (
            pairwise.loc[mask, "p_holm_within_metric"] < 0.05
        ).to_numpy()

    return pd.DataFrame(omnibus_records), pairwise


def generate_plots(df: pd.DataFrame, output_dir: Path) -> None:
    scenarios = sorted(df["scenario"].unique())

    for metric in METRICS:
        fig, axes = plt.subplots(1, len(scenarios), figsize=(15, 5))

        for ax, scenario in zip(axes, scenarios):
            subset = df[df["scenario"] == scenario]
            data = [
                subset.loc[subset["algorithm"] == algorithm, metric].to_numpy()
                for algorithm in ALGORITHMS
            ]

            ax.boxplot(data, tick_labels=ALGORITHMS, showmeans=True)
            ax.set_title(scenario.replace("_", " ").title())
            ax.set_ylabel(metric)
            ax.grid(axis="y", alpha=0.3)

        fig.suptitle(f"Assignment A: {metric}")
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{metric}_paired_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired statistical analysis for Assignment A."
    )
    parser.add_argument(
        "--input",
        default="results/final/assignment_a/assignment_a_runs_10000_revalidated.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/assignment_a_paired_analysis",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(args.input)
    descriptive = descriptive_statistics(df)
    omnibus, pairwise = paired_tests(df)

    descriptive.to_csv(output_dir / "descriptive_statistics.csv", index=False)
    omnibus.to_csv(output_dir / "friedman_tests.csv", index=False)
    pairwise.to_csv(output_dir / "paired_wilcoxon_tests.csv", index=False)

    generate_plots(df, output_dir)

    print("PAIRED ANALYSIS COMPLETED")
    print("Input rows:", len(df))
    print("Scenarios:", df["scenario"].nunique())
    print("Algorithms:", df["algorithm"].nunique())
    print("\nFRIEDMAN TESTS")
    print(omnibus.to_string(index=False))
    print("\nPAIRED WILCOXON TESTS")
    print(pairwise.to_string(index=False))
    print("\nOUTPUT DIRECTORY:", output_dir.resolve())


if __name__ == "__main__":
    main()
