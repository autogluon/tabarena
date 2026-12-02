from __future__ import annotations

import json
import re

import pandas as pd
import pytest

from tabarena.plot.interactive.per_dataset_explorer import (
    BEYONDARENA_SIZE_BUCKETS,
    MAX_HIGHLIGHTS,
    build_per_dataset_explorer_html,
    dataset_records,
    imputed_counts,
    method_records,
    per_dataset_points,
    tied_with_best,
)

_METHOD_INFO = pd.DataFrame(
    [
        {
            "method": "CAT (default)",
            "method_type": "config",
            "method_subtype": "default",
            "config_type": "CAT",
            "display_name": "CatBoost",
            "method_class": "model",
            "reference_url": "https://catboost.ai",
        },
        {
            "method": "CAT (tuned)",
            "method_type": "hpo",
            "method_subtype": "tuned",
            "config_type": "CAT",
            "display_name": "CatBoost",
            "method_class": "model",
            "reference_url": "https://catboost.ai",
        },
        {
            "method": "AutoGluon 1.6 (extreme, 4h)",
            "method_type": "baseline",
            "method_subtype": None,
            "config_type": None,
            "display_name": "AutoGluon 1.6 (extreme, 4h)",
            "method_class": "system",
            "reference_url": None,
        },
    ],
)


def _results_per_split() -> pd.DataFrame:
    rows = []
    # Two datasets, two splits each. CatBoost (tuned) wins on `alpha`, the system on `beta`.
    errors = {
        ("alpha", "CAT (default)"): [0.30, 0.32],
        ("alpha", "CAT (tuned)"): [0.10, 0.12],
        ("alpha", "AutoGluon 1.6 (extreme, 4h)"): [0.20, 0.22],
        ("beta", "CAT (default)"): [1.00, 1.20],
        ("beta", "CAT (tuned)"): [0.80, 0.90],
        ("beta", "AutoGluon 1.6 (extreme, 4h)"): [0.40, 0.50],
    }
    for (dataset, method), values in errors.items():
        for fold, value in enumerate(values):
            rows.append(
                {
                    "dataset": dataset,
                    "fold": fold,
                    "method": method,
                    "metric_error": value,
                    "time_train_s": 10.0,
                    "time_infer_s": 0.5,
                    "metric": "log_loss" if dataset == "alpha" else "rmse",
                    "problem_type": "binary" if dataset == "alpha" else "regression",
                    "imputed": False,
                },
            )
    return pd.DataFrame(rows)


def _results_with_imputation() -> pd.DataFrame:
    """The system could not run on `beta`, so its score there is imputed."""
    df = _results_per_split()
    imputed = (df["dataset"] == "beta") & (df["method"] == "AutoGluon 1.6 (extreme, 4h)")
    df.loc[imputed, "imputed"] = True
    return df


def test_imputed_pairs_are_dropped_for_that_dataset_only():
    points = per_dataset_points(_results_with_imputation()).set_index(["dataset", "method"])
    # Gone where it was imputed...
    assert ("beta", "AutoGluon 1.6 (extreme, 4h)") not in points.index
    # ...and still there where it actually ran.
    assert ("alpha", "AutoGluon 1.6 (extreme, 4h)") in points.index
    # The ranks on `beta` are now over the two methods that ran, not three.
    assert points.loc[("beta", "CAT (tuned)"), "rank"] == pytest.approx(1.0)
    assert points.loc[("beta", "CAT (default)"), "rank"] == pytest.approx(2.0)
    # `alpha` is untouched.
    assert points.loc[("alpha", "AutoGluon 1.6 (extreme, 4h)"), "rank"] == pytest.approx(2.0)


def test_imputed_counts_are_per_dataset():
    counts = imputed_counts(_results_with_imputation())
    assert counts["beta"] == 1
    assert counts["alpha"] == 0


@pytest.mark.parametrize("gap", ["imputed", "missing"])
def test_a_method_without_a_measured_result_on_every_split_is_dropped_for_that_dataset(gap):
    """One measured split of two is no mean to set against methods measured on both."""
    df = _results_per_split()
    split = (df["dataset"] == "beta") & (df["method"] == "AutoGluon 1.6 (extreme, 4h)") & (df["fold"] == 1)
    df = df.assign(imputed=split) if gap == "imputed" else df[~split]
    points = per_dataset_points(df).set_index(["dataset", "method"])
    assert ("beta", "AutoGluon 1.6 (extreme, 4h)") not in points.index
    assert ("alpha", "AutoGluon 1.6 (extreme, 4h)") in points.index
    assert points.loc[("beta", "CAT (tuned)"), "rank"] == pytest.approx(1.0)
    counts = imputed_counts(df)
    assert counts["beta"] == 1
    assert counts["alpha"] == 0


def test_explorer_reports_the_smaller_field(tmp_path):
    out = build_per_dataset_explorer_html(
        results_per_split=_results_with_imputation(),
        method_info=_METHOD_INFO,
        trajectories=None,
        dataset_metadata=None,
        default_contender="CatBoost (tuned)",
        save_path=tmp_path / "per_dataset_explorer.html",
    )
    config = _config(out.read_text(encoding="utf-8"))
    by_key = {d["key"]: d for d in config["datasets"]}
    # The page says why one dataset's field is smaller than the other's.
    assert by_key["beta"]["skipped"] == 1
    assert "skipped" not in by_key["alpha"] or by_key["alpha"]["skipped"] == 0
    # The caller's choice of contender wins over the mean-rank fallback.
    assert config["methods"][config["defaultContender"]]["name"] == "CatBoost (tuned)"


def _trajectories() -> pd.DataFrame:
    rows = []
    for dataset in ("alpha", "beta"):
        for n_configs, err in ((1, 0.30), (5, 0.20), (25, 0.10)):
            rows.append(
                {
                    "dataset": dataset,
                    "method": "CatBoost",
                    "n_configs": n_configs,
                    "err": err,
                    "imp": err * 100,
                    "train_s": 10.0 * n_configs,
                    "infer_s": 0.5,
                    "x_train": n_configs,
                    "x_infer": 0.1,
                    "imputed": 0.0,
                },
            )
    return pd.DataFrame(rows)


def _config(html: str) -> dict:
    return json.loads(re.search(r"const CONFIG = (\{.*?\});\n", html, re.S).group(1))


def _points(html: str) -> list[dict]:
    return json.loads(re.search(r"const POINTS = (\[.*?\]);\n", html, re.S).group(1))


def test_method_records_name_variant_and_family():
    records = method_records(_METHOD_INFO).set_index("method")
    assert records.loc["CAT (tuned)", "name"] == "CatBoost (tuned)"
    # `base` is what the per-dataset trajectory frame is keyed on, so both variants of a model
    # have to collapse onto the same one or picking a contender lights up nothing.
    assert records.loc["CAT (tuned)", "base"] == "CatBoost"
    assert records.loc["CAT (default)", "base"] == "CatBoost"
    assert records.loc["CAT (tuned)", "variant"] == "Tuned"
    assert records.loc["CAT (tuned)", "family"] == "Tree-based"
    # A system is typed from `method_class`, never from its name.
    assert records.loc["AutoGluon 1.6 (extreme, 4h)", "family"] == "System"
    assert records.loc["AutoGluon 1.6 (extreme, 4h)", "variant"] == ""


def test_method_records_shade_a_tagged_system():
    # method_info.csv holds the tags as a tuple repr.
    info = _METHOD_INFO.assign(tags=["()", "()", "('with-llm', 'closed-source-api')"])
    records = method_records(info).set_index("method")
    assert records.loc["AutoGluon 1.6 (extreme, 4h)", "shade"] == "with-llm"
    assert records.loc["AutoGluon 1.6 (extreme, 4h)", "api"]
    assert records.loc["CAT (default)", "shade"] is None


def test_per_dataset_points_are_the_leaderboard_terms():
    points = per_dataset_points(_results_per_split()).set_index(["dataset", "method"])
    # Improvability is per split against the best on that split, then averaged.
    assert points.loc[("alpha", "CAT (tuned)"), "imp"] == pytest.approx(0.0)
    expected = ((1 - 0.10 / 0.30) + (1 - 0.12 / 0.32)) / 2 * 100
    assert points.loc[("alpha", "CAT (default)"), "imp"] == pytest.approx(expected)
    # Ranks are per split too, so a method that is second on both splits has mean rank 2.
    assert points.loc[("alpha", "AutoGluon 1.6 (extreme, 4h)"), "rank"] == pytest.approx(2.0)
    assert points.loc[("beta", "AutoGluon 1.6 (extreme, 4h)"), "rank"] == pytest.approx(1.0)


def test_per_dataset_points_carry_mean_fit_and_infer_time():
    frame = _results_per_split()
    slow = (frame["dataset"] == "alpha") & (frame["method"] == "CAT (tuned)")
    frame.loc[slow, "time_train_s"] = [30.0, 50.0]
    frame.loc[slow, "time_infer_s"] = [1.0, 3.0]
    points = per_dataset_points(frame).set_index(["dataset", "method"])
    assert points.loc[("alpha", "CAT (tuned)"), "train_s"] == pytest.approx(40.0)
    assert points.loc[("alpha", "CAT (tuned)"), "infer_s"] == pytest.approx(2.0)
    assert points.loc[("beta", "CAT (tuned)"), "infer_s"] == pytest.approx(0.5)


def test_per_dataset_points_without_prediction_times():
    points = per_dataset_points(_results_per_split().drop(columns=["time_infer_s"]))
    assert points["infer_s"].isna().all()
    assert points["train_s"].notna().all()


def test_dataset_records_fall_back_without_metadata():
    records = dataset_records(_results_per_split(), None)
    assert list(records["dataset"]) == ["alpha", "beta"]
    assert list(records["name"]) == ["alpha", "beta"]
    assert list(records["task"]) == ["binary", "regression"]
    assert list(records["splits"]) == [2, 2]


def test_build_per_dataset_explorer(tmp_path):
    metadata = pd.DataFrame(
        [
            {
                "dataset": "alpha",
                "dataset_name": "Alpha set",
                "num_instances": 500,
                "num_features": 7,
                "num_classes": 2,
                "max_train_rows": 400,
                "domain": "finance",
            },
            {
                "dataset": "beta",
                "dataset_name": "Beta set",
                "num_instances": 200_000,
                "num_features": 3,
                "num_classes": -1,
                "max_train_rows": 160_000,
                "domain": "physics",
            },
        ],
    )
    out = build_per_dataset_explorer_html(
        results_per_split=_results_per_split(),
        method_info=_METHOD_INFO,
        trajectories=_trajectories(),
        dataset_metadata=metadata,
        save_path=tmp_path / "per_dataset_explorer.html",
        title="Per-dataset results",
    )
    assert out is not None
    html = out.read_text(encoding="utf-8")
    config = _config(html)

    assert [d["name"] for d in config["datasets"]] == ["Alpha set", "Beta set"]
    assert config["datasets"][0]["domain"] == "finance"
    # -1 classes is the regression sentinel and must not reach the page as a class count.
    assert config["datasets"][1].get("classes") == -1
    assert config["trajectoryMethods"] == ["CatBoost"]
    assert len(config["trajectory"]["rows"]) == 6
    assert config["trajectory"]["cols"] == ["d", "m", "n", "x", "e", "i"]

    # One record per (dataset, method), indexed into the two lists above.
    points = _points(html)
    assert len(points) == 6
    assert {p["d"] for p in points} == {0, 1}
    assert {p["m"] for p in points} == {0, 1, 2}
    # Mean fit and prediction time over the splits, and the tooltip line that shows the latter.
    assert {p["t"] for p in points} == {10.0}
    assert {p["it"] for p in points} == {0.5}
    assert "Mean infer: <b>${fmtTime(p.it)}</b>" in html
    # A row of the ranked list names both times in its hover text.
    assert "`, ${fmtTime(p.t)} to fit`" in html
    assert "`, ${fmtTime(p.it)} to predict`" in html

    # The page opens on the method with the best mean rank: CatBoost (tuned) is 1st on alpha
    # and 2nd on beta, against the system's 2nd and 1st, and CatBoost (default)'s 3rd and 3rd.
    contender = config["methods"][config["defaultContender"]]
    assert contender["name"] in {"CatBoost (tuned)", "AutoGluon 1.6 (extreme, 4h)"}


def test_explorer_carries_the_split_regime_and_arena_size_buckets(tmp_path):
    metadata = pd.DataFrame(
        [
            {"dataset": "alpha", "max_train_rows": 400, "task_type": "temporal"},
            {"dataset": "beta", "max_train_rows": 160_000, "task_type": "grouped"},
        ],
    )
    out = build_per_dataset_explorer_html(
        results_per_split=_results_per_split(),
        method_info=_METHOD_INFO,
        dataset_metadata=metadata,
        save_path=tmp_path / "per_dataset_explorer.html",
        size_buckets=BEYONDARENA_SIZE_BUCKETS,
    )
    config = _config(out.read_text(encoding="utf-8"))
    assert [d["split"] for d in config["datasets"]] == ["temporal", "grouped"]
    assert [b["key"] for b in config["sizeBuckets"]] == ["tiny", "small", "medium", "large"]
    assert config["sizeBuckets"][-1]["max"] is None


def test_build_per_dataset_explorer_without_trajectories(tmp_path):
    """The list half still ships when a cell has no per-dataset trajectory frame."""
    out = build_per_dataset_explorer_html(
        results_per_split=_results_per_split(),
        method_info=_METHOD_INFO,
        trajectories=None,
        dataset_metadata=None,
        save_path=tmp_path / "per_dataset_explorer.html",
    )
    assert out is not None
    config = _config(out.read_text(encoding="utf-8"))
    assert config["trajectoryMethods"] == []
    assert config["trajectory"]["rows"] == []


def test_the_list_sits_beside_the_detail_with_counted_filters(tmp_path):
    """From 1100px the dataset list and the chosen dataset share a row; each filter chip counts the
    datasets it would leave, and the two choices on the page are numbered.
    """
    html = build_per_dataset_explorer_html(
        results_per_split=_results_per_split(),
        method_info=_METHOD_INFO,
        trajectories=None,
        dataset_metadata=None,
        save_path=tmp_path / "per_dataset_explorer.html",
    ).read_text(encoding="utf-8")
    assert "@media (min-width: 1100px)" in html
    assert '<div class="pd-main" id="main">' in html
    assert "function syncFilterCounts()" in html
    assert html.count('<span class="pd-step">') == 2


def test_the_list_beside_the_detail_keeps_the_size_and_winner_columns(tmp_path):
    """Beside the detail the list still shows each dataset's training rows, features and winner, the
    counts in their short form; only the tie count is left to the row's hover and the detail.
    """
    html = build_per_dataset_explorer_html(
        results_per_split=_results_per_split(),
        method_info=_METHOD_INFO,
        trajectories=None,
        dataset_metadata=None,
        save_path=tmp_path / "per_dataset_explorer.html",
    ).read_text(encoding="utf-8")
    hidden_beside_the_detail = re.findall(r'\{ key: "(\w+)"[^}]*?wide: true', html)
    assert hidden_beside_the_detail == ["tied"]
    assert '{ key: "train_rows", label: "Train rows", short: "Rows"' in html
    assert "function fmtCount(v)" in html


def _paired_splits(errors_by_method: dict[str, list[float]], dataset: str = "gamma") -> pd.DataFrame:
    rows = []
    for method, errors in errors_by_method.items():
        for fold, error in enumerate(errors):
            rows.append(
                {
                    "dataset": dataset,
                    "fold": fold,
                    "method": method,
                    "metric_error": error,
                    "time_train_s": 1.0,
                    "problem_type": "binary",
                    "metric": "roc_auc",
                    "imputed": False,
                },
            )
    return pd.DataFrame(rows)


def test_tied_with_best_separates_a_clear_loser_from_a_near_tie():
    """Six paired splits: a method worse on every split is significantly worse (one-sided
    Wilcoxon, p = 1/64), one that trades wins with the best is tied, and the best is tied with
    itself.
    """
    frame = _paired_splits(
        {
            "best": [0.10, 0.11, 0.12, 0.10, 0.11, 0.12],
            "loser": [0.20, 0.21, 0.22, 0.20, 0.21, 0.22],
            "close": [0.11, 0.10, 0.13, 0.09, 0.12, 0.11],
        },
    )
    tied = tied_with_best(frame).set_index("method")
    assert tied.loc["best", "tied"] is True
    assert tied.loc["best", "p"] is None
    assert tied.loc["loser", "tied"] is False
    assert tied.loc["loser", "p"] == pytest.approx(1 / 64)
    assert tied.loc["close", "tied"] is True


def test_tied_with_best_is_unknown_with_too_few_splits():
    """Below five paired splits the one-sided test cannot reject at 0.05, so no verdict."""
    tied = tied_with_best(_paired_splits({"best": [0.1] * 4, "other": [0.2] * 4})).set_index("method")
    assert tied.loc["best", "tied"] is True
    assert tied.loc["other", "tied"] is None
    tied = tied_with_best(_paired_splits({"best": [0.1] * 5, "other": [0.2] * 5})).set_index("method")
    assert tied.loc["other", "tied"] is False


def test_per_dataset_points_carry_std_and_the_tie_flag():
    points = per_dataset_points(_results_per_split()).set_index(["dataset", "method"])
    assert points.loc[("alpha", "CAT (default)"), "std"] == pytest.approx(pd.Series([0.30, 0.32]).std())
    # Two splits are too few for the test, so the flag is unknown, except for the best method,
    # which is tied with itself.
    assert points.loc[("alpha", "CAT (tuned)"), "tied"] is True
    assert points.loc[("alpha", "CAT (default)"), "tied"] is None


def test_explorer_points_carry_spread_and_tie_fields(tmp_path):
    frame = _paired_splits(
        {
            "CAT (tuned)": [0.10, 0.11, 0.12, 0.10, 0.11, 0.12],
            "CAT (default)": [0.20, 0.21, 0.22, 0.20, 0.21, 0.22],
        },
    )
    method_info = _METHOD_INFO
    path = build_per_dataset_explorer_html(
        results_per_split=frame,
        method_info=method_info,
        dataset_metadata=None,
        save_path=tmp_path / "explorer.html",
    )
    html = path.read_text(encoding="utf-8")
    points = json.loads(re.search(r"const POINTS = (\[.*?\]);\n", html, re.S).group(1))
    by_method = {p["m"]: p for p in points}
    names = list(method_info["method"])
    tuned = by_method[names.index("CAT (tuned)")] if "CAT (tuned)" in names else None
    assert tuned is not None
    assert tuned["b"] == 1
    assert tuned["s"] == pytest.approx(pd.Series([0.10, 0.11, 0.12, 0.10, 0.11, 0.12]).std(), rel=1e-2)
    default = by_method[names.index("CAT (default)")]
    assert default["b"] == 0
    assert '"significance"' in html
    # These results carry no prediction time, so no point has one for the tooltip to show.
    assert all(p.get("it") is None for p in points)


def test_rows_without_a_trajectory_say_so_instead_of_swallowing_the_click(tmp_path):
    out = build_per_dataset_explorer_html(
        results_per_split=_results_per_split(),
        method_info=_METHOD_INFO,
        trajectories=None,
        dataset_metadata=None,
        default_contender="CatBoost (tuned)",
        save_path=tmp_path / "per_dataset_explorer.html",
    )
    html = out.read_text(encoding="utf-8")
    assert "const hasTraj = trajIndexOf(p.m) >= 0;" in html
    assert "No tuning trajectory was published for this method" in html
    assert ".pd-rankrow.no-traj { cursor: default; }" in html


def test_default_highlights_skip_unknown_names_and_the_contender(tmp_path):
    out = build_per_dataset_explorer_html(
        results_per_split=_results_per_split(),
        method_info=_METHOD_INFO,
        trajectories=_trajectories(),
        dataset_metadata=None,
        default_contender="AutoGluon 1.6 (extreme, 4h)",
        default_highlights=["CatBoost (tuned)", "not a method", "AutoGluon 1.6 (extreme, 4h)", "CatBoost (tuned)"],
        save_path=tmp_path / "per_dataset_explorer.html",
    )
    config = _config(out.read_text(encoding="utf-8"))
    names = [config["methods"][i]["name"] for i in config["defaultHighlights"]]
    # A name that is not in the cell, the contender itself and a repeat are all dropped.
    assert names == ["CatBoost (tuned)"]
    assert config["maxHighlights"] == MAX_HIGHLIGHTS


def test_explorer_opens_without_highlights_by_default(tmp_path):
    out = build_per_dataset_explorer_html(
        results_per_split=_results_per_split(),
        method_info=_METHOD_INFO,
        dataset_metadata=None,
        save_path=tmp_path / "per_dataset_explorer.html",
    )
    assert _config(out.read_text(encoding="utf-8"))["defaultHighlights"] == []


def test_the_page_can_mark_and_hide_methods(tmp_path):
    out = build_per_dataset_explorer_html(
        results_per_split=_results_per_split(),
        method_info=_METHOD_INFO,
        dataset_metadata=None,
        save_path=tmp_path / "per_dataset_explorer.html",
    )
    html = out.read_text(encoding="utf-8")
    for element in ('id="markpick"', 'id="marks"', 'id="hidepick"', 'id="hiddenlist"'):
        assert element in html
    # One shape and one colour per allowed mark, and the reader's hidden methods share the host's
    # exclusion path.
    assert html.count('"diamond", "triangle", "square", "down"') == 1
    assert all(f"--mark-{slot}:" in html for slot in range(1, MAX_HIGHLIGHTS + 1))
    assert "EXCLUDED = new Set([...HOST_EXCLUDED, ...state.hidden]);" in html
