"""Row samplers: which rows of a train side a method may learn from."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol

import numpy as np
import pandas as pd

from tabarena.pipeline.element import element

if TYPE_CHECKING:
    from data_foundry.schema import RowBudget
    from data_foundry.task import TrainIndex

    from tabarena.method import FitContext

SAMPLE_BOUND = "sample_bound"
"""The size rule a record states when the sampler of its method gave fewer rows than Data Foundry drew."""


class RowSampler(Protocol):
    """Picks the rows of a train side that a method is fitted on, within the row budget.

    A sampler whose class states ``within_draw = True`` returns rows of ``TrainIndex.default_rows`` only. The
    feature steps are then fitted on that draw and the model on the sampler's rows of it (:func:`feature_rows`).
    """

    seeded: ClassVar[bool]
    """False when the rows do not depend on the seed."""

    def __call__(self, rows: TrainIndex, *, budget: RowBudget | None, seed: int, ctx: FitContext) -> np.ndarray:
        """Positions into the train side, at most ``budget.train`` of them."""
        ...


@element("container_sample", version=1)
@dataclass(frozen=True)
class ContainerSample:
    """The rows Data Foundry drew for the row budget: the same rows for every method."""

    seeded: ClassVar[bool] = False

    def __call__(self, rows: TrainIndex, *, budget: RowBudget | None, seed: int, ctx: FitContext) -> np.ndarray:
        return np.asarray(rows.default_rows)


@element("stratified_subsample", version=2)
@dataclass(frozen=True)
class StratifiedSubsample:
    """At most ``max_rows`` rows, drawn within the rows Data Foundry drew, with the structure of the task kept.

    The rows come in two steps. The first is the draw of Data Foundry for the row budget
    (``TrainIndex.default_rows``): the same rows for every method, cached with the outputs of the feature steps.
    The second is this sampler's draw within the first one, per method and seed, and not cached. The feature
    steps are fitted on the first draw and the model on the second (``within_draw``), so a method that fits on
    fewer rows reads the feature cache that every other method reads.

    The second draw is Data Foundry's sampler (``data_foundry.sampling.sample_train_positions``) with the task's
    rules, as Data Foundry draws the first one:

    * a temporal task keeps its newest year, extended back in time until it holds the rows, and a random sample of
      those, where Data Foundry draws its rows that way (``train_sampling.default`` is ``newest_year``, or the task
      states no sampling). A numeric time column without a unit (``time_unit``) has no year: it keeps the newest
      half of the rows, or the newest rows of the sample where the half holds fewer, and a random sample of those;
    * a grouped task keeps whole groups, taken in a random order that interleaves the groups of each class (a
      group's class is its most frequent one);
    * a task sampled by time value keeps whole time values;
    * any other task gets random rows, each class with its share.

    Rows are stratified on the column ``train_sampling.stratify_on`` names, else on the class of a classification
    task. The order of the rows that the draw sees is drawn by the seed too, so rows and classes that tie are
    broken by the seed. Data Foundry has no task that is both temporal and grouped.

    With ``max_cells``, also at most that many cells: the rows times the feature columns of the task, as it
    ships them. A wide task then gets fewer rows, so the cost of a fit on the sample is bounded for it too. The
    cells bound leaves ``min_rows`` rows, however wide the task is. A first draw within the bounds is the sample.

    The sampling unit is kept whole whenever two whole units fit the sample, and the sample then holds two
    units or more: inner validation needs two. Where the draw above holds one, it is drawn again among the units
    that leave room for the smallest one, and where that holds one too, those units are taken whole in an order
    the seed draws. Rows of a single unit cannot be split by unit for validation, so when no two units fit, the
    rows are drawn across the units as on a task without a unit, and no unit is whole.

    With ``above_classes``, the bounds hold for a classification task with more classes than that and for no
    other task: every other task gets the rows Data Foundry drew, as under :class:`ContainerSample`. It is the
    size rule of a method whose cost grows with the classes of a task. The classes are those the task states, so
    the rule is the same on every split of it.
    """

    max_rows: int
    max_cells: int | None = None
    min_rows: int = 1
    above_classes: int | None = None
    seeded: ClassVar[bool] = True
    within_draw: ClassVar[bool] = True

    def __call__(self, rows: TrainIndex, *, budget: RowBudget | None, seed: int, ctx: FitContext) -> np.ndarray:
        default = np.asarray(rows.default_rows)
        if self.above_classes is not None and _class_count(rows) <= self.above_classes:
            return default
        n = min(self.max_rows, budget.train if budget else len(default), len(default))
        if self.max_cells is not None:
            n = min(n, max(self.max_cells // max(1, len(rows.info.features)), self.min_rows, 1))
        if n >= len(default):
            return default
        return _draw_within(rows, np.sort(default), n, seed)


def _class_count(rows: TrainIndex) -> int:
    """The classes the task of ``rows`` states, 0 for a regression."""
    return 0 if rows.info.problem_type == "regression" else len(rows.info.classes)


def stratified_positions(
    y: pd.Series, *, n: int, keep_whole: pd.Series | None, seed: int, stratify: bool = True
) -> np.ndarray:
    """Draw at most ``n`` positions of ``y``, sorted ascending.

    Without ``keep_whole`` each class gets its share of the ``n`` rows, by largest remainder, and classes with
    one remainder get the rows left in an order the seed draws. The shares are computed in whole numbers, so
    equal remainders are equal. With ``keep_whole`` (one key per row), whole keys are drawn in random order and
    a key is taken when all its rows still fit, so the result can hold fewer than ``n`` rows. When no key fits,
    part of the smallest key is drawn.
    The draw depends on the data only through its content: classes and keys count in the order of
    their first row, so renaming them changes nothing.
    """
    total = len(y)
    if n >= total:
        return np.arange(total)
    if n < 1:
        raise ValueError(f"Cannot draw {n} rows.")
    rng = np.random.default_rng(seed)
    if keep_whole is not None:
        codes, keys = pd.factorize(keep_whole.to_numpy(), use_na_sentinel=False)
        sizes = np.bincount(codes, minlength=len(keys))
        taken, room = [], n
        for key in rng.permutation(len(keys)):
            if sizes[key] <= room:
                taken.append(key)
                room -= sizes[key]
        if not taken:  # no key fits: the row count is the hard cap, so part of the smallest key
            return np.sort(rng.choice(np.flatnonzero(codes == int(np.argmin(sizes))), size=n, replace=False))
        return np.flatnonzero(np.isin(codes, taken))
    if not stratify:
        return np.sort(rng.choice(total, size=n, replace=False))
    codes, classes = pd.factorize(y.to_numpy(), use_na_sentinel=False)
    counts = np.bincount(codes, minlength=len(classes)).astype(np.int64)
    take, remainder = np.divmod(n * counts, total)
    shuffled = [rng.permutation(np.flatnonzero(codes == c)) for c in range(len(classes))]
    tie = rng.permutation(len(classes))  # drawn after the rows, which then do not depend on it
    order = tie[np.argsort(-remainder[tie], kind="stable")]
    take[order[: n - take.sum()]] += 1
    return np.sort(np.concatenate([rows[:k] for rows, k in zip(shuffled, take, strict=True)]))


_TIME, _UNIT, _STRATUM = "__time__", "__unit__", "__stratum__"
"""The columns of the frame :func:`_draw_within` hands Data Foundry's sampler."""


def _draw_within(rows: TrainIndex, default: np.ndarray, n: int, seed: int) -> np.ndarray:
    """``n`` rows or fewer of the ascending positions ``default``, drawn by :class:`StratifiedSubsample`'s rules."""
    from data_foundry.sampling import sample_train_positions

    info, roles, sampling = rows.info, rows.info.column_roles, rows.info.train_sampling
    rng = np.random.default_rng(seed)
    at = default[rng.permutation(len(default))]  # the order the draw sees: ties go by the seed
    random_state = int(rng.integers(2**32))
    kind = sampling.unit if sampling is not None else ("groups" if roles.group else "rows")
    unit = None if rows.sampling_unit is None else rows.sampling_unit.to_numpy()[at]
    frame = pd.DataFrame(index=pd.RangeIndex(len(at)))
    time_on = roles.time if sampling is None or sampling.default == "newest_year" else None
    pool = np.arange(len(at))  # the positions of `at` the draw takes rows from
    if time_on is not None:
        times = rows.read_features([time_on])[time_on].iloc[at].to_numpy()
        if roles.time_unit is None and not pd.api.types.is_datetime64_any_dtype(times):
            newest_first = np.argsort(times, kind="stable")[::-1]  # rows of one time value in an order the seed drew
            pool, time_on = np.sort(newest_first[: max(n, -(-len(at) // 2))]), None
        else:
            frame[_TIME] = times
    stratify_on = sampling.stratify_on if sampling is not None and sampling.stratify_on else None
    if stratify_on is None and info.problem_type != "regression":
        stratify_on = info.target
    if stratify_on is not None:
        values = rows.y if stratify_on == info.target else rows.read_features([stratify_on])[stratify_on]
        frame[_STRATUM] = values.to_numpy()[at]
    if unit is not None:
        frame[_UNIT] = pd.factorize(unit, use_na_sentinel=False)[0]

    def draw(positions: np.ndarray, *, whole: bool) -> np.ndarray | None:
        try:
            return sample_train_positions(
                frame,
                positions,
                n,
                time_on=_TIME if _TIME in frame else None,
                time_unit=roles.time_unit,
                group_on=_UNIT if whole and kind == "groups" else None,
                stratify_on=_STRATUM if _STRATUM in frame else None,
                whole_values_of=_UNIT if whole and kind != "groups" else None,
                random_state=random_state,
            )
        except ValueError:  # a single unit holds more rows than the sample
            return None

    if unit is None:
        return np.sort(at[draw(pool, whole=False)])
    codes = frame[_UNIT].to_numpy()
    sizes = np.bincount(codes[pool], minlength=codes.max() + 1)
    smallest = np.sort(sizes[sizes > 0])[:2]
    if len(smallest) < 2 or smallest.sum() > n:  # no two whole units fit: rows across the units
        return np.sort(at[draw(pool, whole=False)])
    among = pool[sizes[codes[pool]] <= n - smallest[0]]  # the units that leave room for the smallest one
    for positions in (pool, among):
        picked = draw(positions, whole=True)
        if picked is not None and len(np.unique(codes[picked])) >= 2:
            return np.sort(at[picked])
    y = pd.Series(codes[among])  # whole units in an order the seed draws, each one that still fits
    return np.sort(at[among[stratified_positions(y, n=n, keep_whole=y, seed=seed)]])


def feature_rows(
    sampler: RowSampler, rows: np.ndarray, default_rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """The train rows the feature steps are fitted on, and the positions among them the model is fitted on.

    The feature steps are fitted on the rows a sampler returns, and the model on all of them, unless the
    sampler draws within the rows Data Foundry drew (``within_draw``): the steps are then fitted on that draw,
    whose cache entries every method shares, and the model on the sampler's rows of it.

    Args:
        sampler: The sampler of the fit.
        rows: The positions into the train side that it returned.
        default_rows: The positions Data Foundry drew (``TrainIndex.default_rows``), ascending.

    Returns:
        The positions into the train side for the feature steps, and the ascending positions into those rows for
        the model, or ``None`` where the model is fitted on all of them.

    Raises:
        ValueError: A sampler that draws within the draw of Data Foundry returned a row outside it.
    """
    rows = np.asarray(rows)
    if not getattr(sampler, "within_draw", False):
        return rows, None
    default = np.asarray(default_rows)
    picked = np.sort(rows)
    if np.array_equal(picked, default):
        return default, None
    at = np.searchsorted(default, picked)
    if (at >= len(default)).any() or not np.array_equal(default[np.minimum(at, len(default) - 1)], picked):
        raise ValueError(f"{type(sampler).__name__} draws within the rows Data Foundry drew and returned others.")
    return default, at
