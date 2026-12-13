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
    """Picks the rows of a train side that a method is fitted on, within the row budget."""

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


@element("stratified_subsample", version=1)
@dataclass(frozen=True)
class StratifiedSubsample:
    """At most ``max_rows`` rows: stratified by class, or whole sampling units where the task names a unit.

    Where single rows may be drawn, each class keeps its share of the sample. Where the task names a sampling
    unit (a group, a time value), the units are gone through in an order the seed draws and each one that
    still fits is taken whole. Such a draw does not look at the classes: the sample has the class shares of
    its units, and a class that only the other units hold is missing from it.

    With ``max_cells``, also at most that many cells: the rows times the feature columns of the task, as it
    ships them. A wide task then gets fewer rows, so the cost of a fit on the sample is bounded for it too. The
    cells bound leaves ``min_rows`` rows, however wide the task is.

    The sampling unit is kept whole whenever two whole units fit the sample, and the sample then holds two
    units or more: a unit that would leave no room for a second one is not drawn. Rows of a single unit cannot be
    split by unit for validation, so when no two units fit, the rows are drawn across the units, by class as on
    a task without a unit, and no unit is whole. A task whose rows are all of one unit gets a part of that unit,
    drawn without a look at the classes. The rule counts units and not classes: a sample of two whole units can
    hold a class in one of them only.

    With ``above_classes``, the bounds hold for a classification task with more classes than that and for no
    other task: every other task gets the rows Data Foundry drew, as under :class:`ContainerSample`, and so does
    a task above it whose draw is within the bounds already. It is the size rule of a method whose cost grows
    with the classes of a task. The classes are those the task states, so the rule is the same on every split
    of it. Without ``above_classes`` the sampler draws its own rows on every task, also where the bounds are
    above the rows Data Foundry drew.
    """

    max_rows: int
    max_cells: int | None = None
    min_rows: int = 1
    above_classes: int | None = None
    seeded: ClassVar[bool] = True

    def __call__(self, rows: TrainIndex, *, budget: RowBudget | None, seed: int, ctx: FitContext) -> np.ndarray:
        default = np.asarray(rows.default_rows)
        if self.above_classes is not None and _class_count(rows) <= self.above_classes:
            return default
        n = min(self.max_rows, budget.train if budget else len(rows), len(rows))
        if self.max_cells is not None:
            n = min(n, max(self.max_cells // max(1, len(rows.info.features)), self.min_rows, 1))
        if self.above_classes is not None and n >= len(default):
            return default
        unit, stratify = rows.sampling_unit, rows.info.problem_type != "regression"
        picked = stratified_positions(rows.y, n=n, keep_whole=unit, seed=seed, stratify=stratify)
        if unit is None or unit.iloc[picked].nunique(dropna=False) >= 2 or unit.nunique(dropna=False) < 2:
            return picked
        codes, keys = pd.factorize(unit.to_numpy(), use_na_sentinel=False)
        sizes = np.bincount(codes, minlength=len(keys))
        smallest = np.sort(sizes)[:2]
        if smallest.sum() > n:  # no two whole units fit
            return stratified_positions(rows.y, n=n, keep_whole=None, seed=seed, stratify=stratify)
        # Two fit, and the draw took one that left no room: draw among the units that leave room for the smallest.
        among = np.flatnonzero(sizes[codes] <= n - smallest[0])
        return among[stratified_positions(rows.y.iloc[among], n=n, keep_whole=unit.iloc[among], seed=seed)]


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
