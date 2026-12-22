"""Imputation by status and policy: which runs are stand-ins, where their value comes from, and the flags."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bencheval.evaluator import BenchmarkEvaluator
from bencheval.imputation import ImputationPolicy, common_tasks, impute, imputed_share
from bencheval.schema import ResultsSchema, SchemaError, check_results

SCHEMA = ResultsSchema(seed="seed", numeric=("time_train_s",))
ERRORS = {"RF": [0.5, 0.1, 0.3, 0.6, 0.2], "A": [0.2, 0.4, 0.2, 0.1, 0.1], "B": [0.9, 0.8, 0.7, 0.3, 0.3]}
CELLS = [("d", 0), ("d", 1), ("d", 2), ("e", 0), ("e", 1)]


def _results() -> pd.DataFrame:
    rows = [
        {"method": m, "task": t, "seed": s, "metric_error": e, "time_train_s": 10.0 * (i + 1), "kind": m.lower()}
        for i, (m, errors) in enumerate(ERRORS.items())
        for (t, s), e in zip(CELLS, errors, strict=True)
    ]
    return pd.DataFrame(rows)


def _without(data: pd.DataFrame, method: str, *cells: tuple[str, int]) -> pd.DataFrame:
    gone = (data.method == method) & pd.MultiIndex.from_frame(data[["task", "seed"]]).isin(cells)
    return data[~gone].reset_index(drop=True)


def test_a_missing_run_takes_the_row_of_the_reference_and_is_flagged():
    data = _without(_results(), "A", ("d", 2))
    filled = impute(data, ImputationPolicy(reference="RF"), SCHEMA, keep=["kind"])

    check_results(filled, SCHEMA)
    assert len(filled) == 15 and list(filled.columns) == [*data.columns, "imputed", "impute_method"]
    row = filled.set_index(["method", "task", "seed"]).loc[("A", "d", 2)]
    assert (row.metric_error, row.time_train_s, row.imputed, row.impute_method) == (0.3, 10.0, True, "RF")
    assert row.kind == "a", "a column that describes the method keeps the method's value"
    assert filled.imputed.sum() == 1 and (filled.impute_method[~filled.imputed] == "").all()
    assert imputed_share(filled, SCHEMA).to_dict() == {"RF": 0.0, "A": 0.2, "B": 0.0}
    assert common_tasks(filled, SCHEMA) == ["e"]

    legacy = BenchmarkEvaluator(seed_column="seed", columns_to_agg_extra=["time_train_s"]).fillna_data(
        data.drop(columns="kind"), df_fillna=data[data.method == "RF"].drop(columns="kind"), imputed_col="imputed"
    )
    key = ["method", "task", "seed"]
    pd.testing.assert_frame_equal(
        filled.sort_values(key)[[*key, "metric_error", "time_train_s", "imputed"]].reset_index(drop=True),
        legacy.sort_values(key)[[*key, "metric_error", "time_train_s", "imputed"]].reset_index(drop=True),
    )


def test_a_status_decides_which_rows_are_results():
    data = _results().assign(status="ok")
    data.loc[(data.method == "B") & (data.task == "e") & (data.seed == 0), "status"] = "failed"
    data = _without(data, "B", ("e", 1))
    filled = impute(data, ImputationPolicy(reference=("RF",)), SCHEMA).set_index(["method", "task", "seed"])

    assert filled.loc[("B", "e", 0), ["metric_error", "status", "imputed"]].tolist() == [0.6, "failed", True]
    assert filled.loc[("B", "e", 1), ["metric_error", "status", "imputed"]].tolist() == [0.2, "missing", True]
    assert filled.loc[("B", "d", 0), ["status", "imputed"]].tolist() == ["ok", False]


def test_the_worst_result_of_the_task_stands_in_by_default():
    data = _without(_results(), "A", ("d", 0), ("e", 1))
    filled = impute(data, schema=SCHEMA).set_index(["method", "task", "seed"])
    assert filled.loc[("A", "d", 0), ["metric_error", "impute_method"]].tolist() == [0.9, "B"]
    assert filled.loc[("A", "e", 1), ["metric_error", "impute_method"]].tolist() == [0.3, "B"]

    legacy = BenchmarkEvaluator(seed_column="seed", columns_to_agg_extra=["time_train_s"]).fillna_data(
        data.drop(columns="kind"), fillna_method="worst"
    )
    assert sorted(legacy.metric_error) == sorted(filled.metric_error)


def test_a_failed_seed_never_scores_better_than_the_seeds_that_ran():
    data = _without(_results(), "B", ("d", 1))
    plain = impute(data, ImputationPolicy(reference="RF"), SCHEMA).set_index(["method", "task", "seed"])
    guarded = impute(data, ImputationPolicy(reference="RF", never_better_than_own=True), SCHEMA)
    guarded = guarded.set_index(["method", "task", "seed"])
    assert plain.loc[("B", "d", 1)].metric_error == 0.1, "the reference is far better than B on its other seeds"
    assert guarded.loc[("B", "d", 1)].metric_error == pytest.approx((0.9 + 0.7) / 2)

    worse = _without(_results(), "A", ("d", 0))
    kept = impute(worse, ImputationPolicy(reference="RF", never_better_than_own=True), SCHEMA)
    assert kept.set_index(["method", "task", "seed"]).loc[("A", "d", 0)].metric_error == 0.5, "the reference is worse"


def test_a_task_with_too_many_failed_seeds_is_imputed_whole():
    data = _without(_results(), "A", ("d", 0), ("d", 1), ("e", 0))
    policy = ImputationPolicy(reference="RF", never_better_than_own=True, whole_task_above=1 / 3)
    filled = impute(data, policy, SCHEMA).set_index(["method", "task", "seed"])

    assert filled.loc["A"].imputed.to_dict() == {
        ("d", 0): True,
        ("d", 1): True,
        ("d", 2): True,
        ("e", 0): True,
        ("e", 1): True,
    }
    assert filled.loc[("A", "d", 2)].metric_error == 0.3, "the reference value, above A's own 0.2"
    assert filled.loc[("A", "d", 1)].metric_error == 0.2, "A's own mean, above the reference's 0.1"
    lenient = impute(data, ImputationPolicy(reference="RF", whole_task_above=0.7), SCHEMA)
    assert lenient.set_index(["method", "task", "seed"]).loc["A"].imputed.sum() == 3
    unlimited = impute(data, ImputationPolicy(reference="RF", whole_task_above=None), SCHEMA)
    assert unlimited.set_index(["method", "task", "seed"]).loc["A"].imputed.sum() == 3, "no limit: failed seeds only"
    with pytest.raises(ValueError, match="a share between 0 and 1"):
        ImputationPolicy(whole_task_above=2)


def test_a_chain_of_references_and_a_cell_none_of_them_has():
    data = _without(_without(_results(), "RF", ("d", 0), ("e", 0)), "A", ("d", 0), ("e", 0))
    data = _without(data, "B", ("e", 0))
    grid = pd.DataFrame(CELLS, columns=["task", "seed"])
    filled = impute(data, ImputationPolicy(reference=("RF", "B")), SCHEMA, splits=grid)
    filled = filled.set_index(["method", "task", "seed"])

    assert filled.loc[("A", "d", 0), ["metric_error", "impute_method"]].tolist() == [0.9, "B"]
    assert filled.loc[("RF", "d", 0), ["metric_error", "impute_method"]].tolist() == [0.9, "B"]
    unfilled = filled.loc[("A", "e", 0)]
    assert np.isnan(unfilled.metric_error) and unfilled.imputed and unfilled.impute_method == ""
    with pytest.raises(SchemaError, match="column 'metric_error' has 3 missing values"):
        check_results(filled.reset_index(), SCHEMA)

    splits = pd.DataFrame({"task": ["d", "f"], "seed": [0, 0]})
    on_grid = impute(_results(), ImputationPolicy(reference="RF"), SCHEMA, splits=splits)
    assert len(on_grid) == 6 and on_grid[on_grid.task == "f"].metric_error.isna().all()

    with pytest.raises(ValueError, match=r"the reference methods \['XGB'\] are not in the results"):
        impute(data, ImputationPolicy(reference=("RF", "XGB")), SCHEMA)
    mixed = _results().assign(kind=lambda d: d.kind.where(d.index != 0, "other"))
    with pytest.raises(SchemaError, match=r"column 'kind' has more than one value for the methods \['RF'\]"):
        impute(mixed, ImputationPolicy(reference="RF"), SCHEMA, keep=["kind"])
