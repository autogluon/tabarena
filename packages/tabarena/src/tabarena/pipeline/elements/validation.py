"""Inner validation splits: which rows of a train side each fold model fits and which it validates.

TabArena builds the folds for every regime (IID, grouped, temporal) and hands a method explicit row
positions. Every function here returns positions into the rows of ``train``, in the order of ``train.y``.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
import pandas as pd

from tabarena.pipeline.element import RECORDED_WHEN_SET, element
from tabarena.pipeline.elements.sampler import stratified_positions

if TYPE_CHECKING:
    from collections.abc import Callable

    from data_foundry.task import TrainData

    from tabarena.method import FitContext

TINY_MAX_INSTANCES = 500
"""At or below this many rows (groups, when labels are per group) the default folds are repeated."""
TINY_REPEATS = 5
"""The repeats of the default folds of such a task."""

SplitKind = Literal["kfold", "blocked", "forward", "holdout", "model_oof"]

TINY = "tiny"
"""The rule of a small train side: 5 folds, repeated (:func:`tiny_rule`)."""
GAP_DROPPED = "gap_dropped"
"""The rule of a splitter that keeps the gap (``DefaultValidation(gap=True)``) on a temporal train side whose gap
leaves a fold too few rows to fit on: the folds are cut without the gap (:data:`GAP_MIN_FIT_SHARE`)."""
GAP_MIN_FIT_SHARE = 0.1
"""The gap is kept while every fold keeps this share of the rows it fits on without the gap, and every fold stays
a fold. Below it a fold validates a fit on a sliver of the rows, which says little about the method."""


class NoFitRowsError(ValueError):
    """The rules of a split leave a fold without a row to fit on."""


@dataclass(frozen=True)
class Fold:
    """One inner fold, as row positions into train."""

    fit: np.ndarray
    validate: np.ndarray
    stop: np.ndarray | None = None
    """Rows taken from the fit side for early stopping; ``None``: the model stops on ``validate``."""


@dataclass(frozen=True)
class InnerSplits:
    """The inner folds of one train side.

    ``folds`` holds ``n_folds`` folds per repeat, repeat after repeat. A row can be in no fold at all:
    the oldest block of forward windows is never validated, and ``dropped`` rows are in no side.
    """

    folds: tuple[Fold, ...]
    n_folds: int
    n_rows: int
    repeats: int = 1
    kind: SplitKind = "kfold"
    dropped: np.ndarray | None = None
    """Rows in no fit and no validation side: a rare class under the default rule."""
    rules: tuple[str, ...] = ()
    """The rules that read the size of the train side and changed these folds: :data:`TINY`, :data:`GAP_DROPPED`."""

    def sides(self) -> list[tuple[np.ndarray, ...]]:
        """``(fit, validate)`` per fold, with the stop rows as a third array for a fold that has them.

        The rows are positions into ``train.without(dropped)``: the form AutoGluon takes as ``custom_splits``.
        """
        position = np.arange(self.n_rows)
        if self.dropped is not None and len(self.dropped):
            kept = np.ones(self.n_rows, dtype=bool)
            kept[self.dropped] = False
            position = np.cumsum(kept) - 1
        folds = [(fold.fit, fold.validate, *(() if fold.stop is None else (fold.stop,))) for fold in self.folds]
        return [tuple(position[rows] for rows in fold) for fold in folds]

    def pairs(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """``(fit, validate)`` per fold as positions into ``train.without(dropped)``."""
        return [fold[:2] for fold in self.sides()]

    def fold_of(self) -> np.ndarray:
        """Per repeat and train row, the position in ``folds`` of the fold that validates the row; -1 for none."""
        out = np.full((max(self.repeats, 1), self.n_rows), -1, dtype=np.int32)
        for i, fold in enumerate(self.folds):
            out[i // max(self.n_folds, 1), fold.validate] = i
        return out


class ValidationSplitter(Protocol):
    """Builds the inner folds of a train side. ``None`` means one fit on all rows and no validated rows."""

    def __call__(self, train: TrainData, *, seed: int) -> InnerSplits | None: ...


# --- the built-in splitters ---------------------------------------------------------------------------------


@element("default_validation", version=2)
@dataclass(frozen=True)
class DefaultValidation:
    """Default inner folds: stratified, grouped, or blocked in time, by the task's regime."""

    folds: int = 8
    small_up_to: int = dataclasses.field(default=TINY_MAX_INSTANCES, metadata=RECORDED_WHEN_SET)
    """A train side with at most this many rows (groups, where labels are per group) gets 5 folds, repeated."""
    small_repeats: int = dataclasses.field(default=TINY_REPEATS, metadata=RECORDED_WHEN_SET)
    """The repeats of the folds of such a train side. Temporal tasks never repeat."""
    temporal: Literal["blocked", "forward"] = "blocked"
    """BeyondArena's blocked folds; forward windows as an ablation."""
    gap: bool = False
    """Leave the outer gap out around each validation block. The default does not, as BeyondArena's blocked
    folds never did: a validation block sits next to its fit rows in time. Keeping the gap is an ablation."""
    keep_entities_apart: bool = True
    """Repeat the outer rule that keeps test entities out of train."""
    rare: Literal["drop", "fit_only", "validate"] = "drop"
    """What happens to the rows of a rare class."""
    rare_min_rows: int = 2
    """A class with fewer rows, or fewer groups, is rare."""
    stop_fraction: float | None = None
    """Share of each fit side set apart for early stopping; ``None``: a model stops on its validation rows."""

    def __call__(self, train: TrainData, *, seed: int) -> InnerSplits:
        k, repeats = tiny_rule(train, self.folds, up_to=self.small_up_to, repeats=self.small_repeats)
        splits = self.split(train, k=k, repeats=repeats, seed=seed)
        if (k, repeats) == (self.folds, 1) or splits.kind == "forward":  # forward windows read neither number
            return splits
        return dataclasses.replace(splits, rules=(TINY, *splits.rules))

    def split(self, train: TrainData, *, k: int, repeats: int, seed: int) -> InnerSplits:
        """The folds of the task's regime with ``k`` folds and ``repeats`` repeats (one repeat on temporal tasks).

        With :attr:`gap`, on a temporal task whose gap leaves a fold too few rows to fit on
        (:data:`GAP_MIN_FIT_SHARE`), the folds are cut without the gap, and they name the rule
        :data:`GAP_DROPPED`. A gap as long as the train side is such a case.
        """
        cols, outer = train.info.column_roles, train.info.outer
        entity = cols.entity if self.keep_entities_apart else None
        lone = rare_class_rows(train, min_rows=self.rare_min_rows)
        rare = {"fit_only": lone if self.rare == "fit_only" else None, "drop": lone if self.rare == "drop" else None}
        if cols.time is not None:
            gap = cols.gap if self.gap else None
            if self.temporal == "forward":
                if outer.n_repeats == 0:
                    raise ValueError(
                        "Forward windows repeat the test windows of the outer split, and these rows have none: "
                        "state the outer split (its repeats and test fraction), or use blocked folds."
                    )
                windows = {"n": min(4, outer.n_repeats), "test_fraction": outer.test_fraction}
                splits = _gap_where_it_fits(
                    lambda gap: forward_windows(train, **windows, gap=gap, keep_apart=entity, **rare), gap
                )
            else:
                splits = _gap_where_it_fits(
                    lambda gap: blocked_folds(train, k=k, gap=gap, keep_apart=entity, **rare), gap
                )
        elif _whole_keys(train) is not None:
            splits = _entities_kept_apart(
                group_kfold(train, k=k, repeats=repeats, stratified=outer.stratified, seed=seed, **rare), train, entity
            )
        else:
            splits = _entities_kept_apart(
                stratified_kfold(train, k=k, repeats=repeats, seed=seed, **rare), train, entity
            )
        if self.stop_fraction is None:
            return splits
        return _with_stop_rows(splits, train, fraction=self.stop_fraction, seed=seed)


@element("kfold", version=2)
@dataclass(frozen=True)
class KFold:
    """``k`` folds and ``repeats`` repeats, cut by the task's regime and with the rules of the default."""

    k: int
    repeats: int = 1

    def __call__(self, train: TrainData, *, seed: int) -> InnerSplits:
        return DefaultValidation().split(train, k=self.k, repeats=self.repeats, seed=seed)


@element("holdout", version=2)
@dataclass(frozen=True)
class Holdout:
    """One validation side of about ``fraction`` of the rows: the newest rows on temporal tasks, whole
    groups on grouped ones, stratified rows otherwise, with the rows of a validated entity out of the fit side as
    in the default folds. Rare classes follow the default rule, and as in the default no gap is left between the
    fit rows and the validated ones.

    Whole time values and whole groups come before the fraction. Where the newest time value alone holds more
    than ``fraction`` of the rows, its rows are the validation side; where no whole group fits into the fraction,
    the smallest group is.
    """

    fraction: float

    def __call__(self, train: TrainData, *, seed: int) -> InnerSplits:
        if not 0 < self.fraction < 1:
            raise ValueError(f"fraction must be between 0 and 1, got {self.fraction!r}.")
        cols, n = train.info.column_roles, len(train.y)
        lone = rare_class_rows(train)
        if cols.time is not None:
            try:
                windows = forward_windows(
                    train, n=1, test_fraction=self.fraction, gap=None, keep_apart=cols.entity, drop=lone
                )
            except NoFitRowsError:
                windows = _newest_time_value(train, keep_apart=cols.entity, drop=lone)
            return dataclasses.replace(windows, n_folds=1, kind="holdout")
        usable, rows = _split_rows(n, None, lone)
        keys = _whole_keys(train)
        picked = stratified_positions(
            train.y.iloc[rows],
            n=max(1, round(self.fraction * len(rows))),
            keep_whole=None if keys is None else keys.iloc[rows],
            seed=seed,
            stratify=train.info.problem_type != "regression",
        )
        if keys is not None:
            picked = _whole_or_smallest(_codes(keys.iloc[rows]), picked)
        folds = _folds_around(usable, [rows[picked]], train)
        splits = InnerSplits(folds, n_folds=1, n_rows=n, kind="holdout", dropped=_none_if_empty(lone))
        return _entities_kept_apart(splits, train, cols.entity)


@element("holdout_above", version=1)
@dataclass(frozen=True)
class HoldoutAbove:
    """The default folds on a train side of at most ``rows`` rows, one :class:`Holdout` of ``fraction`` above.

    A bag of ``folds`` fold models fits the train side ``folds`` times; above ``rows`` a holdout fits it once, on
    ``1 - fraction`` of the rows, which costs about ``folds`` times less. The folds and the holdout follow the
    task's regime as :class:`DefaultValidation` and :class:`Holdout` do: whole groups, the newest rows in time,
    entities kept apart.
    """

    rows: int
    fraction: float = 0.2
    folds: int = 5

    def __call__(self, train: TrainData, *, seed: int) -> InnerSplits:
        return self.splitter(len(train.y))(train, seed=seed)

    def splitter(self, n_rows: int) -> DefaultValidation | Holdout:
        """The splitter of a train side of ``n_rows`` rows."""
        if n_rows <= self.rows:
            return DefaultValidation(folds=self.folds)
        return Holdout(fraction=self.fraction)


def _newest_time_value(train: TrainData, *, keep_apart: str | None, drop: np.ndarray | None) -> InnerSplits:
    """One forward window whose validation side is the rows of the newest time value, whatever their share.

    Raises:
        NoFitRowsError: No row is older than the newest time value, or none is left once the groups, units and
            entities of the validated rows are out of the fit side.
    """
    axis = _TimeAxis.of(train, None, drop)
    validate = axis.rows[axis.value_of_row == len(axis.counts) - 1]
    fit = np.zeros(len(train.y), dtype=bool)
    if len(validate):
        older, _ = axis.gap_bounds(validate, None)
        fit = axis.usable & (axis.code >= 0) & (axis.code < older)
        fit = _keys_apart(fit, validate, train)
    fit = _entities_apart(fit, validate, train, keep_apart)
    if not len(fit):
        raise NoFitRowsError("The rows give no holdout in time: no row to fit on is older than the newest time value.")
    return InnerSplits(
        (Fold(fit, validate),), n_folds=1, n_rows=len(train.y), kind="forward", dropped=_none_if_empty(drop)
    )


def _whole_or_smallest(keys: np.ndarray, picked: np.ndarray) -> np.ndarray:
    """``picked`` when it holds whole keys only, else the positions of the smallest key (the first of that size).

    Raises:
        NoFitRowsError: The rows have one key, so a validation side of whole keys leaves no row to fit on.
    """
    inside = np.zeros(len(keys), dtype=bool)
    inside[picked] = True
    sizes = np.bincount(keys)
    if (np.bincount(keys[inside], minlength=len(sizes)) == sizes)[keys[inside]].all():
        return picked
    if len(sizes) < 2:
        raise NoFitRowsError("The rows give no holdout of whole groups: they are one group.")
    return np.flatnonzero(keys == int(np.argmin(sizes)))


@element("no_validation", version=1)
@dataclass(frozen=True)
class NoValidation:
    """One fit on all sampled rows and no validation predictions."""

    def __call__(self, train: TrainData, *, seed: int) -> None:
        return None


@element("model_oof", version=1)
@dataclass(frozen=True)
class ModelOOF:
    """The model's own out-of-fold estimate from a single fit, on IID tasks; the default folds elsewhere."""

    def __call__(self, train: TrainData, *, seed: int) -> InnerSplits:
        if train.info.column_roles.time is not None or _whole_keys(train) is not None:
            return DefaultValidation()(train, seed=seed)
        return InnerSplits((), n_folds=0, n_rows=len(train.y), kind="model_oof")


def default_splits(train: TrainData, ctx: FitContext) -> InnerSplits:
    """The default inner folds with the data seed of the run, for any method that wants them."""
    return DefaultValidation()(train, seed=ctx.seeds.data)


# --- the fold builders --------------------------------------------------------------------------------------


def tiny_rule(
    train: TrainData, folds: int, *, up_to: int = TINY_MAX_INSTANCES, repeats: int = TINY_REPEATS
) -> tuple[int, int]:
    """``(folds, repeats)`` for a train side: 5 folds and ``repeats`` at or below ``up_to`` rows, else ``(folds, 1)``.

    A task whose labels are per group counts its groups instead of its rows.
    """
    per_group = train.groups is not None and train.info.column_roles.group_labels == "per_group"
    instances = train.groups.nunique(dropna=False) if per_group else len(train.y)
    return (5, repeats) if instances <= up_to else (folds, 1)


def rare_class_rows(train: TrainData, *, min_rows: int = 2) -> np.ndarray:
    """Rows of every class with fewer than ``min_rows`` rows, or fewer groups on a task with groups or units."""
    if train.info.problem_type == "regression":
        return np.empty(0, dtype=np.int64)
    labels, _ = pd.factorize(train.y.to_numpy(), use_na_sentinel=False)
    if len(labels) == 0:
        return np.empty(0, dtype=np.int64)
    keys = _whole_keys(train)
    if keys is None:
        per_class = np.bincount(labels)
    else:
        pairs = pd.DataFrame({"label": labels, "key": pd.factorize(keys.to_numpy(), use_na_sentinel=False)[0]})
        per_class = pairs.drop_duplicates().groupby("label").size().reindex(range(labels.max() + 1)).to_numpy()
    return np.flatnonzero(per_class[labels] < min_rows)


def stratified_kfold(
    train: TrainData,
    *,
    k: int,
    repeats: int,
    seed: int,
    fit_only: np.ndarray | None = None,
    drop: np.ndarray | None = None,
) -> InnerSplits:
    """Repeated k-fold over the rows, stratified by class on a classification task."""
    from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold

    n = len(train.y)
    usable, rows = _split_rows(n, fit_only, drop)
    k = _at_least_two(min(k, len(rows)), "rows")
    if train.info.problem_type == "regression":
        parts = RepeatedKFold(n_splits=k, n_repeats=repeats, random_state=seed).split(rows)
    else:
        labels = _codes(train.y.iloc[rows])
        k = _at_least_two(min(k, int(np.bincount(labels).max())), "rows of the largest class")
        parts = _quiet(RepeatedStratifiedKFold(n_splits=k, n_repeats=repeats, random_state=seed).split(rows, labels))
    folds = _folds_around(usable, [rows[validate] for _, validate in parts], train)
    return InnerSplits(folds, n_folds=k, n_rows=n, repeats=repeats, dropped=_none_if_empty(drop))


def group_kfold(
    train: TrainData,
    *,
    k: int,
    repeats: int,
    stratified: bool,
    seed: int,
    fit_only: np.ndarray | None = None,
    drop: np.ndarray | None = None,
) -> InnerSplits:
    """Repeated k-fold that keeps every group (or unit, on a task without groups) on one side.

    With labels per group the groups themselves are split, stratified by their label. With labels per
    row sklearn's (stratified) group k-fold splits the rows, repeat ``r`` seeded with ``seed + r``.
    The fold count is capped by the number of groups, and one repeat is built when the cap applies.
    """
    from sklearn.model_selection import GroupKFold, RepeatedKFold, RepeatedStratifiedKFold, StratifiedGroupKFold

    n = len(train.y)
    usable, rows = _split_rows(n, fit_only, drop)
    groups = _codes(_whole_keys(train).iloc[rows])
    n_groups = int(groups.max()) + 1 if len(groups) else 0
    if n_groups < k:
        k, repeats = _at_least_two(n_groups, "groups"), 1
    classify = stratified and train.info.problem_type != "regression"
    labels = _codes(train.y.iloc[rows]) if classify else None
    validate = []
    if train.info.column_roles.group_labels == "per_group":
        group_label = None
        if classify:
            group_label = labels[np.unique(groups, return_index=True)[1]]
            k = _at_least_two(min(k, int(np.bincount(group_label).max())), "groups of the largest class")
        cv = (RepeatedStratifiedKFold if classify else RepeatedKFold)(n_splits=k, n_repeats=repeats, random_state=seed)
        for _, held in _quiet(cv.split(np.arange(n_groups), group_label)):
            validate.append(rows[np.isin(groups, held)])
    else:
        for r in range(repeats):
            cv = (StratifiedGroupKFold if classify else GroupKFold)(
                n_splits=k, shuffle=True, random_state=(seed + r) % 2**32
            )
            validate += [rows[held] for _, held in _quiet(cv.split(rows, labels, groups))]
    return InnerSplits(
        _folds_around(usable, validate, train), n_folds=k, n_rows=n, repeats=repeats, dropped=_none_if_empty(drop)
    )


def blocked_folds(
    train: TrainData,
    *,
    k: int,
    gap: float | None,
    keep_apart: str | None,
    fit_only: np.ndarray | None = None,
    drop: np.ndarray | None = None,
) -> InnerSplits:
    """Blocked folds in time: ``k`` blocks of about equal row count along the time column, one repeat.

    Each fold validates one block and fits on all others, newer ones included. Rows with the same time
    stay in one block, so there are never more blocks than distinct times. With ``gap`` the fit side of
    a fold loses the rows within that distance of its validation block, on both sides. With ``keep_apart``
    it also loses the rows whose entity is among the validation rows. A group or unit that a cut passes
    through is validated where its rows fall, and the fit side loses its other rows (:func:`_keys_apart`).
    Rows without a time are in no side.
    """
    axis = _TimeAxis.of(train, fit_only, drop)
    block = _time_blocks(axis.counts, k)
    folds = []
    for b in range(int(block.max()) + 1):
        validate = axis.rows[block[axis.value_of_row] == b]
        fit = axis.usable & (axis.code >= 0)
        fit[validate] = False
        if gap is not None:
            older, newer = axis.gap_bounds(validate, gap)
            fit &= (axis.code < older) | (axis.code >= newer)
        fit = _keys_apart(fit, validate, train)
        folds.append(Fold(_entities_apart(fit, validate, train, keep_apart), validate))
        if len(folds[-1].fit) == 0:
            raise NoFitRowsError(
                f"Block {b} of {int(block.max()) + 1} leaves no row to fit on: the gap, the entity rule and the "
                "groups or units of its rows take every row outside it. Use fewer folds or forward windows, or "
                "switch the gap or the entity rule off."
            )
    return InnerSplits(
        tuple(folds), n_folds=len(folds), n_rows=len(train.y), kind="blocked", dropped=_none_if_empty(drop)
    )


def forward_windows(
    train: TrainData,
    *,
    n: int,
    test_fraction: float,
    gap: float | None,
    keep_apart: str | None,
    fit_only: np.ndarray | None = None,
    drop: np.ndarray | None = None,
) -> InnerSplits:
    """Forward windows in time: up to ``n`` validation windows of ``test_fraction`` of the rows each.

    The newest window ends with the newest row. A fold fits on the rows older than its window, with the
    ``gap`` in front of it, so the oldest rows are never validated and no fold fits the newest ones. The older
    rows of a group or unit that reaches into the window are not fitted (:func:`_keys_apart`). A window
    without a row to fit on is no fold.
    """
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be between 0 and 1, got {test_fraction!r}.")
    axis = _TimeAxis.of(train, fit_only, drop)
    n = max(1, min(n, math.ceil(1 / test_fraction - 1e-9) - 1))
    older_share = (np.cumsum(axis.counts) - axis.counts) / axis.counts.sum()
    starts = 1 - test_fraction * np.arange(n, 0, -1)
    window = np.searchsorted(starts - 1e-12, older_share, side="right") - 1
    folds = []
    for w in range(n):
        validate = axis.rows[window[axis.value_of_row] == w]
        if len(validate) == 0:
            continue
        older, _ = axis.gap_bounds(validate, gap)
        fit = axis.usable & (axis.code >= 0) & (axis.code < older)
        fit = _entities_apart(_keys_apart(fit, validate, train), validate, train, keep_apart)
        if len(fit):
            folds.append(Fold(fit, validate))
    if not folds:
        raise NoFitRowsError("The rows give no forward window: too few distinct times, or a gap as long as the rows.")
    return InnerSplits(
        tuple(folds), n_folds=len(folds), n_rows=len(train.y), kind="forward", dropped=_none_if_empty(drop)
    )


# --- checks -------------------------------------------------------------------------------------------------


def check_inner_splits(folds: InnerSplits | None, train: TrainData) -> None:
    """Cheap checks on a splitter's output. A fit runs them on its splits before it fits anything.

    Raises:
        ValueError: A position is outside the train rows or repeated, a fold's sides overlap, a row is
            validated twice in one repeat, a dropped row is in a fold, a group or unit sits on both
            sides of a fold, or a forward window fits rows that are not older than its validation rows.

    Which kind of split a method uses is its own choice, random folds on a temporal task included; the record
    states the kind.
    """
    if folds is None:
        return
    n = len(train.y)
    if folds.n_rows != n:
        raise ValueError(f"The splits describe {folds.n_rows} rows, the train side has {n}.")
    if len(folds.folds) != folds.n_folds * folds.repeats and folds.kind != "model_oof":
        raise ValueError(f"{len(folds.folds)} folds do not make {folds.repeats} repeats of {folds.n_folds}.")
    dropped = np.zeros(n, dtype=bool)
    if folds.dropped is not None:
        dropped[folds.dropped] = True
    keys = [_codes(s) for s in (train.groups, train.units) if s is not None]
    # the order of the times, which compares datetimes with a zone too; a row without a time is NaN
    times = None if train.time is None or folds.kind != "forward" else train.time.rank(method="dense").to_numpy()
    validated = np.zeros((max(folds.repeats, 1), n), dtype=bool)
    for i, fold in enumerate(folds.folds):
        sides = [fold.fit, fold.validate] + ([] if fold.stop is None else [fold.stop])
        seen = np.zeros(n, dtype=np.int64)
        for side in sides:
            side = np.asarray(side)
            if side.size and (side.min() < 0 or side.max() >= n):
                raise ValueError(f"Fold {i} names rows outside the {n} train rows.")
            np.add.at(seen, side, 1)
        if seen.max(initial=0) > 1:
            raise ValueError(f"Fold {i} has a row twice, or on more than one of its sides.")
        if dropped[np.concatenate(sides)].any():
            raise ValueError(f"Fold {i} holds a dropped row.")
        if len(fold.fit) == 0 or len(fold.validate) == 0:
            raise ValueError(f"Fold {i} has an empty side.")
        repeat = i // max(folds.n_folds, 1)
        if validated[repeat, fold.validate].any():
            raise ValueError(f"A row is validated twice in repeat {repeat}.")
        validated[repeat, fold.validate] = True
        for key in keys:
            if np.isin(key[fold.fit], key[fold.validate]).any():
                raise ValueError(f"Fold {i} has a group or unit on both sides.")
        if times is not None and not np.nanmax(times[fold.fit]) < np.nanmin(times[fold.validate]):
            raise ValueError(f"Forward window {i} fits rows that are not older than its validation rows.")


# --- helpers ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _TimeAxis:
    """The time column of a train side as codes: the distinct times in order, and where each row sits."""

    usable: np.ndarray
    """Per train row: not dropped."""
    code: np.ndarray
    """Per train row: the position of its time among the distinct times of the usable rows; -1 without one."""
    distinct: np.ndarray
    rows: np.ndarray
    """The rows a fold can validate: usable, with a time, and not kept on the fit side."""
    value_of_row: np.ndarray
    """Per row of ``rows``: the position of its time among the distinct times of ``rows``."""
    counts: np.ndarray
    """Rows of ``rows`` per distinct time of ``rows``."""
    gap_unit: str | None
    time_unit: str | None

    @classmethod
    def of(cls, train: TrainData, fit_only: np.ndarray | None, drop: np.ndarray | None) -> _TimeAxis:
        usable, rows = _split_rows(len(train.y), fit_only, drop)
        time = train.time
        if isinstance(time.dtype, pd.DatetimeTZDtype):
            time = time.dt.tz_convert("UTC").dt.tz_localize(None)
        known = usable & time.notna().to_numpy()
        distinct, inverse = np.unique(time.to_numpy()[known], return_inverse=True)
        code = np.full(len(usable), -1, dtype=np.int64)
        code[known] = inverse
        rows = rows[code[rows] >= 0]
        _, value_of_row, counts = np.unique(code[rows], return_inverse=True, return_counts=True)
        roles = train.info.column_roles
        return cls(
            usable, code, distinct, rows, value_of_row, counts, roles.gap_unit, getattr(roles, "time_unit", None)
        )

    def gap_bounds(self, validate: np.ndarray, gap: float | None) -> tuple[int, int]:
        """Codes a fit row may have around a validation block: below the first, or at and above the second."""
        lo, hi = int(self.code[validate].min()), int(self.code[validate].max())
        if gap is None:
            return lo, hi + 1
        if self.gap_unit == "steps":  # distinct time values
            return max(lo - int(gap), 0), hi + int(gap) + 1
        older = _shift_time(self.distinct, self.distinct[lo], -gap, self.gap_unit, time_unit=self.time_unit)
        newer = _shift_time(self.distinct, self.distinct[hi], gap, self.gap_unit, time_unit=self.time_unit)
        return (
            int(np.searchsorted(self.distinct, _like(self.distinct, older), side="left")),
            int(np.searchsorted(self.distinct, _like(self.distinct, newer), side="right")),
        )


def _shift_time(times: np.ndarray, at: Any, by: float, unit: str | None, *, time_unit: str | None) -> Any:
    """``at`` moved by ``by`` units along the time values ``times``: Data Foundry's gap rule."""
    from data_foundry.task import shift_time

    return shift_time(pd.Series(times), at, by, unit, time_unit=time_unit)


def _like(distinct: np.ndarray, value: Any) -> Any:
    return value.to_datetime64() if isinstance(value, pd.Timestamp) else np.asarray(value, dtype=distinct.dtype)


def _time_blocks(counts: np.ndarray, k: int) -> np.ndarray:
    """The block of each distinct time: ``k`` contiguous blocks of about equal row count (BeyondArena's rule)."""
    m = len(counts)
    k = _at_least_two(min(k, m), "distinct times")
    cumulative = np.cumsum(counts)
    cuts, start = [], 0
    for b in range(1, k):
        candidates = np.arange(start, m - (k - b))
        cut = int(candidates[np.argmin(np.abs(cumulative[candidates] - b * cumulative[-1] / k))])
        cuts.append(cut)
        start = cut + 1
    return np.searchsorted(np.asarray(cuts), np.arange(m), side="left")


def _split_rows(n: int, fit_only: np.ndarray | None, drop: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """``(usable, rows)``: the mask of rows that are not dropped, and the positions a fold can validate."""
    usable = np.ones(n, dtype=bool)
    if drop is not None:
        usable[drop] = False
    splittable = usable.copy()
    if fit_only is not None:
        splittable[fit_only] = False
    return usable, np.flatnonzero(splittable)


def _folds_around(usable: np.ndarray, validate: list[np.ndarray], train: TrainData) -> tuple[Fold, ...]:
    """Folds whose fit side is every usable row outside the validation side, units kept apart."""
    units = None if train.units is None or train.groups is None else _codes(train.units)
    folds = []
    for held in validate:
        fit = usable.copy()
        fit[held] = False
        if units is not None:  # a task with groups and units: the groups were split, the units follow
            fit &= ~np.isin(units, units[held])
        folds.append(Fold(np.flatnonzero(fit), np.sort(held)))
    return tuple(folds)


def _keys_apart(fit: np.ndarray, validate: np.ndarray, train: TrainData) -> np.ndarray:
    """A fit mask without the rows whose group or unit is among the validation rows.

    A cut in time can pass through a group, or through a unit that the score counts once. No model then fits
    rows of a group or unit it validates: the rows on the other side of the cut are in neither side of the fold.
    """
    for key in (train.groups, train.units):
        if key is not None:
            codes = _codes(key)
            fit = fit & ~np.isin(codes, codes[validate])
    return fit


def _entities_kept_apart(splits: InnerSplits, train: TrainData, keep_apart: str | None) -> InnerSplits:
    """The folds without the fit rows whose entity is among the validation rows of their fold."""
    if keep_apart is None or train.entities is None:
        return splits
    folds = []
    for fold in splits.folds:
        fit = np.zeros(len(train.y), dtype=bool)
        fit[fold.fit] = True
        folds.append(dataclasses.replace(fold, fit=_entities_apart(fit, fold.validate, train, keep_apart)))
    return dataclasses.replace(splits, folds=tuple(folds))


def _entities_apart(fit: np.ndarray, validate: np.ndarray, train: TrainData, keep_apart: str | None) -> np.ndarray:
    """The fit positions of a mask, without the rows whose entity is among the validation rows."""
    if keep_apart is not None and train.entities is not None:
        entity = train.entities
        fit = fit & ~(entity.isin(entity.iloc[validate].dropna()).to_numpy())
    return np.flatnonzero(fit)


def _with_stop_rows(splits: InnerSplits, train: TrainData, *, fraction: float, seed: int) -> InnerSplits:
    """Every fold with ``fraction`` of its fit side set apart for early stopping.

    On a temporal task these are the newest fit rows; elsewhere a seeded draw, stratified by class and
    with groups kept whole.
    """
    keys, folds = _whole_keys(train), []
    for i, fold in enumerate(splits.folds):
        want = max(1, round(fraction * len(fold.fit)))
        if train.time is not None:
            order = np.argsort(train.time.iloc[fold.fit].to_numpy(), kind="stable")
            picked = np.sort(order[len(order) - want :])
        else:
            picked = stratified_positions(
                train.y.iloc[fold.fit],
                n=want,
                keep_whole=None if keys is None else keys.iloc[fold.fit],
                seed=int(np.random.SeedSequence([seed, i]).generate_state(1)[0]),
                stratify=train.info.problem_type != "regression",
            )
        stop = fold.fit[picked]
        folds.append(Fold(np.setdiff1d(fold.fit, stop), fold.validate, stop))
    return dataclasses.replace(splits, folds=tuple(folds))


def _gap_where_it_fits(cut: Callable[[float | None], InnerSplits], gap: float | None) -> InnerSplits:
    """The folds ``cut`` gives with ``gap``, or the ones it gives without when the gap costs too much.

    The gap costs too much when a fold is lost with it, or when a fold keeps less than
    :data:`GAP_MIN_FIT_SHARE` of the rows it fits on without the gap. The folds cut without the gap name the
    rule :data:`GAP_DROPPED`.

    Raises:
        NoFitRowsError: A fold has no row to fit on without the gap either.
    """
    without = cut(None)
    if gap is None:
        return without
    try:
        held = cut(gap)
    except NoFitRowsError:
        held = None
    if (
        held is not None
        and len(held.folds) == len(without.folds)
        and all(
            len(fold.fit) >= GAP_MIN_FIT_SHARE * len(free.fit)
            for fold, free in zip(held.folds, without.folds, strict=True)
        )
    ):
        return held
    return dataclasses.replace(without, rules=(GAP_DROPPED,))


def _whole_keys(train: TrainData) -> pd.Series | None:
    """The key whose rows stay on one side: the group, or the prediction unit on a task without groups."""
    return train.groups if train.groups is not None else train.units


def _codes(values: pd.Series) -> np.ndarray:
    """Integer codes in order of first appearance, so that renaming classes or groups changes no split."""
    return pd.factorize(values.to_numpy(), use_na_sentinel=False)[0]


def _at_least_two(k: int, what: str) -> int:
    if k < 2:
        raise ValueError(f"An inner split needs at least two folds, and the train side has {k} {what}.")
    return k


def _none_if_empty(rows: np.ndarray | None) -> np.ndarray | None:
    return None if rows is None or len(rows) == 0 else np.asarray(rows)


def _quiet(parts: Any) -> list:
    """Materialise sklearn's splits without its warning about classes smaller than the fold count."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class", category=UserWarning)
        return list(parts)
