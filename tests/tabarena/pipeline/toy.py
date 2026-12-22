"""Toy train and test sides for the pipeline tests, with the fields of Data Foundry's task types."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

PREDICTION = {"log_loss": "proba", "roc_auc": "proba", "accuracy": "label", "f1": "label", "rmse": "value"}
"""The kind of prediction each toy metric takes."""


@dataclass(frozen=True)
class Predictions:
    values: np.ndarray
    kind: str
    index: pd.Index


@dataclass(frozen=True)
class Scorer:
    """A metric bound to rows; called with predictions for a subset of them, it returns the error."""

    metric: str
    y: pd.Series
    classes: tuple | None

    def __call__(self, pred: Predictions) -> float:
        from sklearn import metrics

        y = self.y.loc[pred.index].to_numpy()
        if self.metric == "rmse":
            return float(np.sqrt(np.mean((y - pred.values) ** 2)))
        if self.metric == "log_loss":
            return float(metrics.log_loss(y, pred.values, labels=list(self.classes)))
        if self.metric == "roc_auc":
            return float(1 - metrics.roc_auc_score(y, pred.values[:, 1]))
        if self.metric == "f1":
            return float(1 - metrics.f1_score(y, pred.values, pos_label=self.classes[1]))
        return float(1 - metrics.accuracy_score(y, pred.values))

    def on(self, rows: Any) -> Scorer:
        return dataclasses.replace(self, y=self.y.loc[rows])

    @property
    def rank_only(self) -> bool:
        return self.metric == "roc_auc"


@dataclass(frozen=True)
class Info:
    problem_type: str
    classes: tuple | None
    target: str
    metric: Any
    column_roles: Any
    special: tuple
    outer: Any
    row_budget: Any = None
    train_sampling: Any = None
    grouping_context: str = "none"
    feature_kinds: tuple = ()

    @property
    def features(self) -> list[str]:
        return [name for name, _ in self.feature_kinds]

    def columns(self, kind: str) -> list[str]:
        return [name for name, kind_ in self.feature_kinds if kind_ == kind]


@dataclass(frozen=True)
class Train:
    X: pd.DataFrame
    y: pd.Series
    sample_weight: pd.Series | None
    validation_weight: pd.Series | None
    groups: pd.Series | None
    time: pd.Series | None
    units: pd.Series | None
    entities: pd.Series | None
    info: Info
    scorer: Scorer

    def without(self, rows: np.ndarray | None) -> Train:
        if rows is None or len(rows) == 0:
            return self
        return rows_of(self, np.setdiff1d(np.arange(len(self.y)), rows))


@dataclass(frozen=True)
class Test:
    X: pd.DataFrame
    groups: pd.Series | None
    time: pd.Series | None
    units: pd.Series | None
    info: Info


def rows_of(data: Any, positions: np.ndarray) -> Any:
    """The rows of a train or test side at ``positions``."""
    n = len(data.X)
    fields = {f.name: getattr(data, f.name) for f in dataclasses.fields(data)}
    taken = {
        k: v.iloc[positions] for k, v in fields.items() if isinstance(v, (pd.Series, pd.DataFrame)) and len(v) == n
    }
    return dataclasses.replace(data, **taken)


def as_test(train: Train) -> Test:
    """The rows of a train side as a test side: no labels, no weights."""
    return Test(train.X, train.groups, train.time, train.units, train.info)


def kind_of(dtype: Any) -> str:
    if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(dtype):
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    return "numeric" if pd.api.types.is_numeric_dtype(dtype) else "text"


def toy_data(
    X: pd.DataFrame,
    y: pd.Series | None = None,
    *,
    problem: str = "binary",
    metric: str | None = None,
    special: tuple = (),
    groups: pd.Series | None = None,
    group_labels: str | None = None,
    time: pd.Series | None = None,
    units: pd.Series | None = None,
    entities: pd.Series | None = None,
    sample_weight: pd.Series | None = None,
    context: str = "none",
    roles: dict | None = None,
    outer: dict | None = None,
) -> Train:
    """A train side around a feature frame; a column's kind follows from its dtype or its special feature."""
    if y is None:
        y = pd.Series(np.resize(["c0", "c1"], len(X)), index=X.index, name="target")
    metric = metric or ("rmse" if problem == "regression" else "log_loss")
    classes = None if problem == "regression" else tuple(sorted(y.unique()))
    by_special = {c: s.kind for s in special for c in s.columns}
    column_roles = SimpleNamespace(
        group=("group",) if groups is not None else (),
        group_labels=group_labels or ("per_sample" if groups is not None else None),
        time="time" if time is not None else None,
        time_of="features" if time is not None else None,
        time_unit=None,
        gap=None,
        gap_unit=None,
        unit="unit" if units is not None else None,
        entity="entity" if entities is not None else None,
        sample_weight="weight" if sample_weight is not None else None,
        validation_weight=None,
    )
    for name, value in (roles or {}).items():
        setattr(column_roles, name, value)
    kind = "temporal" if time is not None else "grouped" if groups is not None else "iid"
    outer_split = {
        "kind": kind,
        "n_repeats": 3,
        "n_folds": 3,
        "test_fraction": 0.2,
        "stratified": problem != "regression",
    }
    info = Info(
        problem_type=problem,
        classes=classes,
        target="target",
        metric=SimpleNamespace(name=metric, prediction=PREDICTION[metric]),
        column_roles=column_roles,
        special=special,
        outer=SimpleNamespace(**{**outer_split, **(outer or {})}),
        grouping_context=context,
        feature_kinds=tuple((c, by_special.get(c) or kind_of(X[c].dtype)) for c in X.columns),
    )
    return Train(X, y, sample_weight, None, groups, time, units, entities, info, Scorer(metric, y, classes))


def _entities(rng: np.random.Generator, n: int, entities: int | None, times: pd.Series | None) -> pd.Series | None:
    """An entity per row. On a temporal task an entity lives for a while: it has rows at neighbouring times only."""
    if entities is None:
        return None
    if times is None:
        return pd.Series(rng.integers(0, entities, n), name="entity")
    rank = times.rank(method="first").to_numpy() - 1
    return pd.Series((rank * entities // n + rng.integers(0, 2, n)).astype(int) % entities, name="entity")


def toy_train(
    n: int = 240,
    *,
    problem: str = "binary",
    classes: int = 3,
    rare: tuple[int, ...] = (),
    groups: int | None = None,
    group_labels: str | None = None,
    units: int | None = None,
    time: str | None = None,
    gap: float | None = None,
    gap_unit: str | None = None,
    entities: int | None = None,
    outer: dict | None = None,
    metric: str | None = None,
    weights: bool = False,
    seed: int = 0,
) -> Train:
    """A train side of ``n`` rows.

    Args:
        n: Number of rows.
        problem: ``binary``, ``multiclass`` or ``regression``.
        classes: Number of classes of a multiclass task.
        rare: For each entry, one more class with that many rows.
        groups: Number of groups; rows are spread over them at random.
        group_labels: ``per_sample`` or ``per_group``; with ``per_group`` every group has one label.
        units: Number of prediction units.
        time: ``datetime`` (one row per hour, three rows share each time) or ``numeric``.
        gap: The gap of the outer split.
        gap_unit: The unit of ``gap``.
        entities: Number of entities whose test rows the outer split keeps out of train; on a temporal task
            each has rows at neighbouring times only.
        outer: Fields of the outer split that differ from 3 repeats of 3 folds.
        metric: The task metric; log loss or RMSE when not given.
        weights: Whether the rows have training weights.
        seed: Seed of the draw.
    """
    rng = np.random.default_rng(seed)
    index = pd.RangeIndex(n)
    group = None if groups is None else pd.Series(rng.integers(0, groups, n), index=index, name="group")
    if problem == "regression":
        y = pd.Series(rng.normal(size=n), index=index, name="target")
    else:
        k = 2 if problem == "binary" else classes
        if group_labels == "per_group":
            y = pd.Series(rng.integers(0, k, groups)[group.to_numpy()], index=index, name="target")
        else:
            y = pd.Series(rng.integers(0, k, n), index=index, name="target")
        y = y.map(lambda c: f"c{c}")
        at = 0
        for label, rows in enumerate(rare):
            y.iloc[at : at + rows] = f"rare{label}"
            if group is not None:
                group.iloc[at : at + rows] = groups + label  # a rare class lives in one group of its own
            at += rows
    times = None
    if time == "datetime":
        times = pd.Series(pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.permutation(n) // 3, unit="h"), index=index)
    elif time == "numeric":
        times = pd.Series((rng.permutation(n) // 3).astype(float), index=index)
    return toy_data(
        pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)}, index=index),
        y,
        problem=problem,
        metric=metric,
        groups=group,
        group_labels=group_labels,
        time=times,
        units=None if units is None else pd.Series(rng.integers(0, units, n), index=index, name="unit"),
        entities=_entities(rng, n, entities, times),
        sample_weight=pd.Series(rng.uniform(0.1, 3.0, n), index=index, name="weight") if weights else None,
        roles={"gap": gap, "gap_unit": gap_unit},
        outer=outer,
    )
