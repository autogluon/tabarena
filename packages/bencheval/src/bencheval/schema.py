"""The four dataframe contracts of bencheval, and the checks that hold a frame against them.

``results``
    One row per method and task, or per method, task and seed when a seed column is named. The error column is
    numeric, lower is better and never negative. Every method has a row for every task and seed; fill the gaps
    with :func:`bencheval.imputation.impute` first.
``datasets``
    One row per task, with what is known about it, such as its metric and problem type.
``splits``
    One row per task and seed: the grid a method has to cover.
``methods``
    One row per method, with what is known about it.

Each check raises a :class:`SchemaError` that names the frame, the column, the first rows that break the contract
and how to fix them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd
from pandas.api.types import is_numeric_dtype

if TYPE_CHECKING:
    from collections.abc import Sequence

SHOWN = 10
"""The rows a message lists before it says how many more there are."""


class SchemaError(ValueError, AssertionError):
    """A frame does not meet its contract.

    It is a ``ValueError``. It is an ``AssertionError`` as well, because the checks it replaces were assert
    statements and callers caught those.
    """


@dataclass(frozen=True)
class ResultsSchema:
    """The column names of a results frame.

    Attributes:
        method: The column that names the method.
        task: The column that names the task.
        error: The error column: numeric, lower is better, never negative.
        seed: The column that tells the runs of one task apart (a fold, a repeat, a seed); ``None`` for one
            row per method and task.
        numeric: Further numeric columns that are averaged with the error, such as fit and predict times.
        groupby: Further columns that are part of a task's identity.
    """

    method: str = "method"
    task: str = "task"
    error: str = "metric_error"
    seed: str | None = None
    numeric: tuple[str, ...] = ("time_train_s", "time_infer_s")
    groupby: tuple[str, ...] = ()

    @property
    def cell(self) -> list[str]:
        """The columns that identify one run of a task: the task, the further groupby columns and the seed."""
        return [self.task, *self.groupby, *([self.seed] if self.seed is not None else [])]

    @property
    def key(self) -> list[str]:
        """The columns that identify a row: the method and :attr:`cell`."""
        return [self.method, *self.cell]

    @property
    def unique(self) -> list[str]:
        """The columns that no two rows share: the method, the task and the seed."""
        return [self.method, self.task, *([self.seed] if self.seed is not None else [])]

    @property
    def required(self) -> list[str]:
        """Every column the frame has to have."""
        return [*self.key, self.error, *self.numeric]


def _rows(frame: pd.DataFrame, columns: Sequence[str] | None = None) -> str:
    """The first rows of ``frame`` as text, with a line that counts the rest."""
    shown = frame if columns is None else frame[list(columns)]
    text = shown.head(SHOWN).to_string()
    return text if len(frame) <= SHOWN else f"{text}\n... and {len(frame) - SHOWN:,} more rows"


def _check_frame(data: object, name: str, required: Sequence[str]) -> None:
    """Hold that ``data`` is a frame with unique column names and every column of ``required``."""
    if not isinstance(data, pd.DataFrame):
        raise SchemaError(f"{name}: expected a pandas DataFrame, got {type(data).__name__}.")
    repeated = sorted(set(data.columns[data.columns.duplicated()]))
    if repeated:
        raise SchemaError(f"{name}: the column names {repeated} occur more than once. Fix: keep one column per name.")
    missing = [column for column in required if column not in data.columns]
    if missing:
        in_index = [column for column in missing if column in data.index.names]
        fix = (
            f"The index holds {in_index}: call `data.reset_index()` to make them columns."
            if in_index
            else "Fix: add the columns, or name the ones the frame uses when you create the evaluator."
        )
        raise SchemaError(
            f"{name}: missing required columns {missing}. The frame has {list(data.columns)} "
            f"and the index names {list(data.index.names)}. {fix}"
        )


def _check_keys(data: pd.DataFrame, name: str, columns: Sequence[str], key: Sequence[str] | None = None) -> None:
    """Hold that ``columns`` have no missing value and that no ``key`` occurs twice (``columns`` when ``None``)."""
    key = list(columns if key is None else key)
    for column in columns:
        empty = data[data[column].isna()]
        if len(empty):
            raise SchemaError(
                f"{name}: column {column!r} has {len(empty):,} missing values, in the rows\n{_rows(empty)}\n"
                f"Fix: every row needs a value in {column!r}; drop these rows or fill the column."
            )
    twice = data[data.duplicated(key, keep=False)]
    if len(twice):
        raise SchemaError(
            f"{name}: {len(twice):,} rows share their {key} with another row:\n{_rows(twice.sort_values(key))}\n"
            f"Fix: keep one row per {key}, for example with `data.drop_duplicates({key})`, or average them first."
        )


def check_results(
    data: pd.DataFrame,
    schema: ResultsSchema | None = None,
    *,
    splits: pd.DataFrame | None = None,
    dense: bool = True,
    name: str = "results",
) -> None:
    """Hold a results frame against its contract.

    Args:
        data: The results.
        schema: The column names; the defaults of :class:`ResultsSchema` when ``None``.
        splits: The grid every method has to cover, with the columns of :attr:`ResultsSchema.cell`. The tasks
            and seeds that occur in ``data`` when ``None``.
        dense: Whether every method needs a row for every task and seed.
        name: What the frame is called in a message.

    Raises:
        SchemaError: A column is missing, a key is empty or occurs twice, a numeric column is not numeric or
            has a missing value, an error is negative, or a method lacks a task.
    """
    schema = schema or ResultsSchema()
    _check_frame(data, name, schema.required)
    _check_keys(data, name, schema.key, schema.unique)
    for column in [schema.error, *schema.numeric]:
        if not is_numeric_dtype(data[column]):
            raise SchemaError(
                f"{name}: column {column!r} has the dtype {data[column].dtype} and has to be numeric. "
                f"Fix: `data[{column!r}] = pd.to_numeric(data[{column!r}])`."
            )
        empty = data[data[column].isna()]
        if len(empty):
            raise SchemaError(
                f"{name}: column {column!r} has {len(empty):,} missing values among {len(data):,} rows:\n"
                f"{_rows(empty, [*schema.key, column])}\n"
                "Fix: a run without a result is imputed before it is scored; see `bencheval.imputation.impute`."
            )
    check_error(data, schema, name=name)
    if dense:
        check_dense(data, schema, splits=splits, name=name)


def check_error(data: pd.DataFrame, schema: ResultsSchema, *, name: str = "results") -> None:
    """Hold that no error is negative.

    Raises:
        SchemaError: The error column has a value below 0.
    """
    negative = data[data[schema.error] < 0]
    if len(negative):
        raise SchemaError(
            f"{name}: column {schema.error!r} is below 0 in {len(negative):,} rows "
            f"(lowest value {data[schema.error].min()}):\n{_rows(negative, [*schema.key, schema.error])}\n"
            "An error is lower-is-better and never negative. Fix: pass the error of the metric, such as "
            f"1 - AUC. For a value that is negative by rounding, `data[{schema.error!r}].clip(lower=0)`."
        )


def missing_results(data: pd.DataFrame, schema: ResultsSchema, splits: pd.DataFrame | None = None) -> pd.DataFrame:
    """The method, task and seed combinations that have no row.

    Args:
        data: The results.
        schema: The column names.
        splits: The grid every method has to cover; the tasks and seeds that occur in ``data`` when ``None``.

    Returns:
        One row per missing combination, with the columns of :attr:`ResultsSchema.key`.
    """
    cell = schema.cell
    grid = (data if splits is None else splits)[cell].drop_duplicates()
    wanted = pd.DataFrame({schema.method: data[schema.method].unique()}).merge(grid, how="cross")
    held = wanted.merge(data[schema.key].drop_duplicates(), on=schema.key, how="left", indicator="_held")
    return held.loc[held["_held"] == "left_only", schema.key].sort_values(schema.key).reset_index(drop=True)


def check_dense(
    data: pd.DataFrame, schema: ResultsSchema, *, splits: pd.DataFrame | None = None, name: str = "results"
) -> None:
    """Hold that every method has a row for every task and seed.

    Raises:
        SchemaError: A method lacks a task or a seed of one.
    """
    missing = missing_results(data, schema, splits)
    if missing.empty:
        return
    per_method = missing[schema.method].value_counts()
    n_cells = len((data if splits is None else splits)[schema.cell].drop_duplicates())
    raise SchemaError(
        f"{name}: {len(missing):,} results are missing. {len(per_method):,} of {data[schema.method].nunique():,} "
        f"methods lack a row for some of the {n_cells:,} combinations of {schema.cell}.\n"
        f"Missing rows:\n{_rows(missing)}\n"
        f"Missing rows per method:\n{per_method.head(SHOWN).to_string()}\n"
        "Fix: a leaderboard compares methods on the same tasks. Fill the gaps with "
        "`bencheval.imputation.impute`, or keep only the tasks or the methods that are complete."
    )


def check_datasets(
    datasets: pd.DataFrame, *, task: str = "task", results: pd.DataFrame | None = None, name: str = "datasets"
) -> None:
    """Hold a datasets frame against its contract: one row per task, and a row for every task of ``results``.

    Raises:
        SchemaError: The task column is missing, a task is empty or occurs twice, or a task of ``results`` has
            no row.
    """
    _check_frame(datasets, name, [task])
    _check_keys(datasets, name, [task])
    _check_covers(datasets, name, task, results)


def mixed_metrics(
    datasets: pd.DataFrame, *, task: str = "task", metric: str = "metric", tasks: Sequence | None = None
) -> list[str]:
    """The metrics of the tasks when they have more than one, sorted; an empty list for one metric.

    A mean error over tasks with different metrics adds numbers of different units. Ranks, win rates, Elo and
    improvability compare methods within a task and are not affected.

    Args:
        datasets: The datasets frame.
        task: The task column.
        metric: The column that names the metric of a task; without it the answer is an empty list.
        tasks: The tasks to look at; every task of ``datasets`` when ``None``.
    """
    if metric not in datasets.columns:
        return []
    rows = datasets if tasks is None else datasets[datasets[task].isin(list(tasks))]
    seen = sorted(rows[metric].dropna().astype(str).unique())
    return seen if len(seen) > 1 else []


def check_methods(
    methods: pd.DataFrame, *, method: str = "method", results: pd.DataFrame | None = None, name: str = "methods"
) -> None:
    """Hold a methods frame against its contract: one row per method, and a row for every method of ``results``.

    Raises:
        SchemaError: The method column is missing, a method is empty or occurs twice, or a method of
            ``results`` has no row.
    """
    _check_frame(methods, name, [method])
    _check_keys(methods, name, [method])
    _check_covers(methods, name, method, results)


def check_splits(
    splits: pd.DataFrame,
    *,
    task: str = "task",
    seed: str = "seed",
    datasets: pd.DataFrame | None = None,
    name: str = "splits",
) -> None:
    """Hold a splits frame against its contract: one row per task and seed, of tasks that ``datasets`` lists.

    Raises:
        SchemaError: A column is missing, a key is empty or occurs twice, or a task has no row in ``datasets``.
    """
    _check_frame(splits, name, [task, seed])
    _check_keys(splits, name, [task, seed])
    if datasets is not None:
        unknown = splits[~splits[task].isin(datasets[task])]
        if len(unknown):
            raise SchemaError(
                f"{name}: {unknown[task].nunique():,} tasks have no row in the datasets frame:\n"
                f"{_rows(unknown.drop_duplicates(task), [task])}\nFix: add them to the datasets frame."
            )


def _check_covers(frame: pd.DataFrame, name: str, column: str, results: pd.DataFrame | None) -> None:
    if results is None:
        return
    absent = sorted(set(results[column].dropna()) - set(frame[column]))
    if absent:
        shown = absent[:SHOWN] + ([f"... and {len(absent) - SHOWN:,} more"] if len(absent) > SHOWN else [])
        raise SchemaError(
            f"{name}: {len(absent):,} values of {column!r} in the results have no row: {shown}. "
            f"Fix: add one row per {column} to the {name} frame."
        )
