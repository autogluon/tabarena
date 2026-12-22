"""Values for the runs that have no result, by status and policy.

A leaderboard compares methods on the same tasks, so a run that failed or never happened needs a value before it
is scored. :func:`impute` gives every method a row for every task and seed: its own result where it has one, and
the result of a reference method where it has none. Which runs count as a result is read from a status column,
and how the stand-in is chosen is an :class:`ImputationPolicy`. Imputed rows are flagged, so a leaderboard can show
how much of an entry is imputed and can leave out what is imputed too much.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from .schema import ResultsSchema, SchemaError, _check_frame, _check_keys

if TYPE_CHECKING:
    from collections.abc import Sequence

OK = "ok"
"""The status of a run that has a result."""
MISSING = "missing"
"""The status :func:`impute` gives a run that has no row."""
WORST = "worst"


@dataclass(frozen=True)
class ImputationPolicy:
    """How a run without a result gets its value.

    Attributes:
        reference: The methods whose result stands in, in order: the first one that has a result for the task
            and seed. ``"worst"`` takes the result with the highest error among all methods instead.
        never_better_than_own: The imputed error is at least the method's own mean error on the seeds of the
            task that ran, so a failed seed never scores better than the seeds that finished.
        whole_task_above: A method without a result on more than this share of a task's seeds has every seed
            of the task imputed. ``None`` imputes only the seeds without a result.
    """

    reference: tuple[str, ...] | Literal["worst"] = WORST
    never_better_than_own: bool = False
    whole_task_above: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.reference, str) and self.reference != WORST:
            object.__setattr__(self, "reference", (self.reference,))
        elif not isinstance(self.reference, str):
            object.__setattr__(self, "reference", tuple(self.reference))
        if self.whole_task_above is not None and not 0 <= self.whole_task_above <= 1:
            raise ValueError(f"whole_task_above is a share between 0 and 1, not {self.whole_task_above}.")


def impute(
    data: pd.DataFrame,
    policy: ImputationPolicy | None = None,
    schema: ResultsSchema | None = None,
    *,
    splits: pd.DataFrame | None = None,
    status: str = "status",
    keep: Sequence[str] = (),
    imputed: str = "imputed",
    source: str = "impute_method",
) -> pd.DataFrame:
    """Give every method a row for every task and seed.

    A run has a result when its row has an error and, if ``data`` has a ``status`` column, the status ``"ok"``.
    Every other run of the grid is imputed: its error and its other values are those of the reference's row for
    the same task and seed. A method never stands in for itself.

    Args:
        data: Results with the key columns and the error column of ``schema``. Rows of failed runs may be
            present, with any status other than ``"ok"``, or absent.
        policy: How the stand-in is chosen; the worst result of the task and seed when ``None``.
        schema: The column names; the defaults of :class:`~bencheval.schema.ResultsSchema` when ``None``.
        splits: The grid every method has to cover, with the columns of ``schema.cell``. The tasks and seeds
            that occur in ``data`` when ``None``.
        status: The status column. Without it in ``data``, every row with an error is a result.
        keep: Columns that describe the method and not the run, such as its type. An imputed row keeps the
            method's own value in them.
        imputed: The name of the flag column in the output.
        source: The name of the output column that holds the method that stood in.

    Returns:
        One row per method, task and seed with the columns of ``data``, ``imputed`` (whether the row is a
        stand-in) and ``source`` (the method it came from; empty for an own result). The error is missing in a
        row that no reference could fill. A row without a counterpart in ``data`` has the status ``"missing"``.

    Raises:
        SchemaError: A key column is missing or empty, a key occurs twice, or a column of ``keep`` has more
            than one value for a method.
        ValueError: A named reference is not a method of ``data``.
    """
    policy, schema = policy or ImputationPolicy(), schema or ResultsSchema()
    key, cell, error = schema.key, schema.cell, schema.error
    _check_frame(data, "results", [*key, error])
    _check_keys(data, "results", key, schema.unique)
    if splits is not None:
        _check_frame(splits, "splits", cell)
    keep = [column for column in keep if column in data.columns]
    of_method = _constant_per_method(data, schema.method, keep)

    has_result = data[error].notna() & ((data[status] == OK) if status in data.columns else True)
    own = data[has_result].set_index(key)
    methods = pd.Index(data[schema.method].unique(), name=schema.method)
    if policy.reference != WORST:
        unknown = [name for name in policy.reference if name not in methods]
        if unknown:
            raise ValueError(f"the reference methods {unknown} are not in the results; it has {list(methods)}.")
    grid = (data if splits is None else splits)[cell].drop_duplicates()
    full = pd.MultiIndex.from_frame(pd.DataFrame({schema.method: methods}).merge(grid, how="cross")[key])

    copied = [column for column in data.columns if column not in {*key, status, *keep}]
    held = own[copied].reindex(full)
    ran = pd.Series(full.isin(own.index), index=full)
    per_task = [schema.method, schema.task, *schema.groupby]
    stands_in = ~ran
    if policy.whole_task_above is not None:
        failed_share = (~ran).groupby(level=per_task).transform("mean")
        stands_in |= failed_share > policy.whole_task_above
    own_mean = held[error].where(ran).groupby(level=per_task).transform("mean")
    held.loc[stands_in.to_numpy(), copied] = np.nan
    came_from = pd.Series("", index=full, dtype=object)
    row_cell, row_method = full.droplevel(schema.method), full.get_level_values(schema.method)

    for name, reference in _references(own, policy, schema):
        fills = stands_in.to_numpy() & (came_from == "").to_numpy() & row_cell.isin(reference.index)
        if name is not None:
            fills &= np.asarray(row_method != name)
        if not fills.any():
            continue
        rows = reference.reindex(row_cell[fills])
        held.loc[fills, copied] = rows[copied].to_numpy()
        came_from[fills] = name if name is not None else rows[schema.method].to_numpy()
    if policy.never_better_than_own:
        filled = (came_from != "").to_numpy()
        held.loc[filled, error] = np.fmax(held.loc[filled, error], own_mean[filled])

    out = held.reset_index()
    if status in data.columns:
        stated = data.set_index(key)[status].reindex(full)
        out[status] = stated.fillna(MISSING).to_numpy()
    for column in keep:
        out[column] = out[schema.method].map(of_method[column])
    out[imputed] = stands_in.to_numpy()
    out[source] = came_from.to_numpy()
    return out[[*[column for column in data.columns if column in out.columns], imputed, source]]


def _references(own: pd.DataFrame, policy: ImputationPolicy, schema: ResultsSchema):
    """The frames a stand-in is read from, in order: a name (``None`` for the worst result) and one row per
    task and seed.
    """
    if policy.reference == WORST:
        flat = own.reset_index()
        if flat.empty:
            return
        yield None, flat.loc[flat.groupby(schema.cell)[schema.error].idxmax()].set_index(schema.cell)
        return
    for name in policy.reference:
        if name in own.index.get_level_values(schema.method):
            yield name, own.xs(name, level=schema.method)


def _constant_per_method(data: pd.DataFrame, method: str, columns: Sequence[str]) -> dict[str, dict]:
    """The one value each method has in each of ``columns``.

    Raises:
        SchemaError: A method has more than one value in a column.
    """
    out = {}
    for column in columns:
        grouped = data.groupby(method)[column]
        varying = grouped.nunique(dropna=False)
        varying = varying[varying != 1]
        if len(varying):
            raise SchemaError(
                f"results: column {column!r} has more than one value for the methods {list(varying.index)}. "
                f"Fix: a column in `keep` describes the method, so it has one value per method."
            )
        out[column] = grouped.first().to_dict()
    return out


def imputed_share(data: pd.DataFrame, schema: ResultsSchema | None = None, *, imputed: str = "imputed") -> pd.Series:
    """The share of each method's rows that are imputed, by method."""
    schema = schema or ResultsSchema()
    return data.groupby(schema.method, sort=False)[imputed].mean().rename("imputed_share")


def common_tasks(data: pd.DataFrame, schema: ResultsSchema | None = None, *, imputed: str = "imputed") -> list:
    """The tasks on which no method has an imputed row, in the order they occur."""
    schema = schema or ResultsSchema()
    any_imputed = data.groupby(schema.task, sort=False)[imputed].any()
    return list(any_imputed.index[~any_imputed])
