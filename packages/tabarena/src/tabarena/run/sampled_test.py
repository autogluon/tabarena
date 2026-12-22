"""The test rows a study predicts and scores in place of the whole test side."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tabarena.pipeline.elements.sampler import stratified_positions

if TYPE_CHECKING:
    from data_foundry.task import TestIndex


@dataclass(frozen=True)
class SampledTest:
    """At most ``max_rows`` rows of a test side, drawn without a label or a feature.

    The leaderboard predicts and scores every test row. A study that checks a run path, such as ``smoke``, needs
    fewer: a prediction then costs little whatever the task's test side is, in time and in memory. The sample
    belongs to the plan and never to a method: every method of a study predicts the same rows of a split, and
    no pipeline element can name it.

    With ``max_cells``, also at most that many cells: the rows times the feature columns of the task, as it
    ships them. The cells bound leaves ``min_rows`` rows, however wide the task is.

    The rows are drawn uniformly with the data seed of the split, and the sampling unit of the test side (the
    group, else the scored unit) is kept whole, so a prediction that reads the other rows of its group reads the
    same rows as on the whole side. A unit with more rows than the sample has room for is left out; when no unit
    fits, part of the smallest one is drawn. Labels are not read, so the classes are not balanced: a sample
    can lack a class, and a metric that needs two then gives no finite score. Such an item fails
    (:class:`SampleNotScoredError`), as a failure of the study and not of the method. Keep the sample large
    enough for the rarest class of the tasks it is used on.
    """

    max_rows: int
    max_cells: int | None = None
    min_rows: int = 1

    def __post_init__(self) -> None:
        """The bounds are positive."""
        if self.max_rows < 1 or self.min_rows < 1 or (self.max_cells is not None and self.max_cells < 1):
            raise ValueError(f"The bounds of a test sample are positive: {self}.")

    def size(self, n_rows: int, n_features: int) -> int:
        """The rows the sample has room for on a test side of ``n_rows`` rows and ``n_features`` feature columns."""
        n = min(self.max_rows, n_rows)
        if self.max_cells is not None:
            n = min(n, max(self.max_cells // max(1, n_features), self.min_rows))
        return n

    def positions(self, index: TestIndex, *, seed: int) -> np.ndarray | None:
        """The rows to predict, as ascending positions into the test side; ``None`` for the whole side.

        Args:
            index: The role keys of the test side (``Split.test_index`` or ``SplitReference.test_index``).
            seed: The data seed of the split. The run draws with it, and so does everything that reads the
                results: the same seed gives the same rows.
        """
        n = self.size(len(index), len(index.info.features))
        if n >= len(index):
            return None
        rows = pd.Series(np.arange(len(index)))
        return stratified_positions(rows, n=n, keep_whole=index.sampling_unit, seed=seed, stratify=False)

    def to_dict(self) -> dict[str, Any]:
        """The sample as plain data, as a work item and a record state it."""
        return dataclasses.asdict(self)


class SampleNotScoredError(ValueError):
    """The metric of a task gives no finite score on the sampled test rows of a split."""


def positions_in(whole: np.ndarray, rows: pd.Index | np.ndarray) -> np.ndarray | None:
    """Where stored test predictions stand in their test side; ``None`` when they are the whole side.

    Args:
        whole: The row positions of a test side in the frame, ascending.
        rows: The row positions of the predictions. Each has to be on the test side: a scorer that is handed
            the result refuses predictions of other rows.

    Returns:
        The positions into ``whole``, as ``Split.score`` and ``SplitReference.score`` take them.
    """
    rows = np.asarray(rows)
    return None if len(rows) == len(whole) else np.searchsorted(whole, rows)


def sampled_rows(test_sample: dict | None, index: TestIndex, *, seed: int) -> np.ndarray | None:
    """The positions into the test side that an item with ``test_sample`` predicts; ``None`` for the whole side.

    Args:
        test_sample: The sample as a work item or a record states it (:meth:`SampledTest.to_dict`), or ``None``.
        index: The role keys of the test side.
        seed: The data seed of the split.
    """
    return None if test_sample is None else SampledTest(**test_sample).positions(index, seed=seed)


__all__ = ["SampleNotScoredError", "SampledTest", "positions_in", "sampled_rows"]
