"""The dataframe contracts: a frame that breaks one fails with the column, the rows and the fix."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from bencheval.evaluator import BenchmarkEvaluator
from bencheval.schema import (
    ResultsSchema,
    SchemaError,
    check_datasets,
    check_methods,
    check_results,
    check_splits,
    missing_results,
)

SCHEMA = ResultsSchema(seed="seed", numeric=())


def _results() -> pd.DataFrame:
    rows = [(m, t, s, 0.1 * (i + 1)) for i, m in enumerate("AB") for t in ("t1", "t2") for s in (0, 1)]
    return pd.DataFrame(rows, columns=["method", "task", "seed", "metric_error"])


def test_a_complete_frame_passes_and_the_schema_names_its_columns():
    check_results(_results(), SCHEMA)
    assert SCHEMA.cell == ["task", "seed"] and SCHEMA.key == ["method", "task", "seed"]
    assert ResultsSchema().required == ["method", "task", "metric_error", "time_train_s", "time_infer_s"]
    evaluator = BenchmarkEvaluator(task_col="dataset", seed_column="fold", groupby_columns=["problem_type"])
    assert evaluator.results_schema() == ResultsSchema(task="dataset", seed="fold", groupby=("problem_type",))


def test_a_missing_column_names_the_column_and_an_index_that_holds_it():
    with pytest.raises(SchemaError, match=r"missing required columns \['seed'\]"):
        check_results(_results().drop(columns="seed"), SCHEMA)
    with pytest.raises(SchemaError, match=r"The index holds \['method'\]: call `data.reset_index\(\)`"):
        check_results(_results().set_index("method"), SCHEMA)
    with pytest.raises(SchemaError, match="expected a pandas DataFrame, got dict"):
        check_results({}, SCHEMA)


def test_a_broken_row_is_shown_with_its_fix():
    data = _results()
    twice = pd.concat([data, data.iloc[[2]]], ignore_index=True)
    with pytest.raises(SchemaError, match="2 rows share their") as error:
        check_results(twice, SCHEMA)
    assert re.search(r"A\s+t2\s+0", str(error.value)) and "drop_duplicates" in str(error.value)

    with pytest.raises(SchemaError, match="column 'task' has 1 missing values"):
        check_results(data.assign(task=data.task.where(data.index != 3)), SCHEMA)
    with pytest.raises(SchemaError, match="column 'metric_error' has 1 missing values among 8 rows") as error:
        check_results(data.assign(metric_error=data.metric_error.where(data.index != 5)), SCHEMA)
    assert "bencheval.imputation.impute" in str(error.value)
    with pytest.raises(SchemaError, match=r"has the dtype (object|str) and has to be numeric"):
        check_results(data.assign(metric_error=data.metric_error.astype(str)), SCHEMA)
    with pytest.raises(SchemaError, match=r"is below 0 in 1 rows \(lowest value -0.5\)") as error:
        check_results(data.assign(metric_error=data.metric_error.where(data.index != 0, -0.5)), SCHEMA)
    assert "clip(lower=0)" in str(error.value)


def test_a_method_that_lacks_a_task_is_listed():
    data = _results().iloc[1:]
    assert missing_results(data, SCHEMA).to_dict("records") == [{"method": "A", "task": "t1", "seed": 0}]
    with pytest.raises(SchemaError, match=r"1 results are missing. 1 of 2 methods lack a row for some of the 4"):
        check_results(data, SCHEMA)
    check_results(data, SCHEMA, dense=False)

    splits = pd.DataFrame({"task": ["t1", "t2", "t3"], "seed": [0, 0, 0]})
    assert len(missing_results(_results(), SCHEMA, splits)) == 2, "no method has the task t3"
    with pytest.raises(AssertionError):  # callers caught the assert statements these checks replace
        check_results(data, SCHEMA)
    with pytest.raises(ValueError, match="results are missing"):
        check_results(data, SCHEMA)


def test_the_datasets_methods_and_splits_frames_have_one_row_per_key():
    data = _results()
    datasets = pd.DataFrame({"task": ["t1", "t2"], "metric": ["rmse", "log_loss"]})
    check_datasets(datasets, results=data)
    with pytest.raises(SchemaError, match=r"1 values of 'task' in the results have no row: \['t2'\]"):
        check_datasets(datasets.iloc[:1], results=data)
    with pytest.raises(SchemaError, match="2 rows share their"):
        check_datasets(pd.concat([datasets, datasets.iloc[:1]]))

    check_methods(pd.DataFrame({"method": ["A", "B"], "type": ["tree", "net"]}), results=data)
    with pytest.raises(SchemaError, match=r"methods: 1 values of 'method' in the results have no row: \['B'\]"):
        check_methods(pd.DataFrame({"method": ["A"]}), results=data)

    splits = data[["task", "seed"]].drop_duplicates()
    check_splits(splits, datasets=datasets)
    with pytest.raises(SchemaError, match="1 tasks have no row in the datasets frame"):
        check_splits(splits, datasets=datasets.iloc[:1])
    with pytest.raises(SchemaError, match=r"missing required columns \['seed'\]"):
        check_splits(splits.drop(columns="seed"))
