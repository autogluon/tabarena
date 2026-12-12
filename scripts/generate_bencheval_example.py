"""Regenerate the example tables that bencheval ships (maintainer tool).

Writes ``example_results.csv`` and ``example_datasets.csv`` into bencheval's package data from the hosted
TabArena-v0.1 results: the default config of eight methods on twelve datasets, the first three folds of each.
Per problem type, the datasets are the four with the lowest total training time of those configs. A run that
the hosted results impute has no row, so the tables show real gaps. Run it when the tables should change, then
commit the two files.

    python -P scripts/generate_bencheval_example.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tabarena.contexts import TabArenaContext

METHODS = (
    "LightGBM",
    "XGBoost",
    "RandomForest",
    "NeuralNetFastAI",
    "NeuralNetTorch",
    "ModernNCA_GPU",
    "TabICL_GPU",
    "TabPFNv2_GPU",
)
"""The registry names of the methods; the tables name a method without its hardware suffix."""
FOLDS = 3
PER_PROBLEM_TYPE = 4
OUT = Path(__file__).resolve().parents[1] / "packages" / "bencheval" / "src" / "bencheval" / "data"


def example_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The results and the datasets table."""
    hosted = TabArenaContext().load_results(methods=list(METHODS))
    rows = hosted[(hosted["method_subtype"] == "default") & (hosted["fold"] < FOLDS)]
    cost = rows.groupby(["problem_type", "dataset"])["time_train_s"].sum().reset_index()
    cost = cost.sort_values(["problem_type", "time_train_s", "dataset"])
    datasets = cost.groupby("problem_type").head(PER_PROBLEM_TYPE)["dataset"]

    kept = rows[rows["dataset"].isin(datasets) & ~rows["imputed"]]
    results = pd.DataFrame(
        {
            "method": kept["ta_name"].str.removesuffix("_GPU") + " (default)",
            "task": kept["dataset"],
            "seed": kept["fold"],
            "metric_error": kept["metric_error"],
            "time_train_s": kept["time_train_s"].round(2),
            "time_infer_s": kept["time_infer_s"].round(3),
        }
    ).sort_values(["task", "seed", "method"])
    described = kept[["dataset", "problem_type", "metric"]].drop_duplicates()
    described = described.rename(columns={"dataset": "task"}).sort_values(["problem_type", "task"])
    return results.reset_index(drop=True), described.reset_index(drop=True)


if __name__ == "__main__":
    results, datasets = example_tables()
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "example_results.csv", index=False, float_format="%.10g", lineterminator="\n")
    datasets.to_csv(OUT / "example_datasets.csv", index=False, lineterminator="\n")
    print(
        f"Wrote {len(results)} result rows of {results['method'].nunique()} methods on {len(datasets)} tasks to {OUT}."
    )
