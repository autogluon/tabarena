"""Opaque row ids: the rows a method sees come in a random order and are named by ids that carry no order.

A Data Foundry split indexes its rows by their position in the stored frame, and a temporal container stores its
rows in time order. A method that saw those positions could read the time of a row from its index or from its
place in the frame, also the time of a test row whose time dates the label and is kept from the method. The run
hands a method its rows in a seeded random order, each named by an id drawn as a random permutation, and maps
everything the method returns back to the positions before it is checked, stored or scored.

The feature steps run before the rows are handed over, so the feature cache keeps its keys. The validation
report comes back on the axis of the train rows as the run holds them, and every prediction by the run's row
positions in the order of the rows it predicts.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from data_foundry.task import Predictions, TestData, TrainData

    from tabarena.method.report import FitReport, Validation

TRAIN_STREAM = 0x7261
"""Seeds the train rows' ids apart from every other draw of the run."""
TEST_STREAM = 0x7465
"""Seeds the ids of a test call's rows."""


@dataclasses.dataclass(frozen=True, eq=False)
class RowIds:
    """The order and the ids of a set of rows as a method sees them.

    Attributes:
        order: Per handed row, its position among the rows the run holds.
        ids: Per handed row, its id.
        labels: Per handed row, its index label in the run's data (its row position in the frame).
    """

    order: np.ndarray
    ids: np.ndarray
    labels: np.ndarray

    @classmethod
    def draw(cls, index: pd.Index, seed: int, *, stream: int = TRAIN_STREAM, offset: int = 0) -> RowIds:
        """A random order of the rows of ``index`` and ids ``offset, ..., offset + n - 1`` in random order."""
        rng = np.random.default_rng(np.random.SeedSequence([int(seed) % 2**63, stream, len(index)]))
        order = rng.permutation(len(index))
        ids = rng.permutation(len(index)).astype(np.int64) + offset
        return cls(order=order, ids=ids, labels=np.asarray(index)[order])

    def __len__(self) -> int:
        """The rows."""
        return len(self.ids)

    def _where(self, ids: Any) -> np.ndarray:
        """Per id, its place among the handed rows.

        Raises:
            ValueError: An id is not one of these rows.
        """
        where = pd.Index(self.ids).get_indexer(np.asarray(ids))
        if (where < 0).any():
            raise ValueError(f"{int((where < 0).sum())} predicted rows are no rows the method was given.")
        return where

    def names(self, ids: Any) -> np.ndarray:
        """The run's index labels of handed ids.

        Raises:
            ValueError: An id is not one of these rows.
        """
        return self.labels[self._where(ids)]

    def hand(self, data: Any) -> Any:
        """``data`` (train or test) in the handed order with its rows named by their ids; a train side's scorer
        is bound to the same ids.
        """
        n, changes = len(self.ids), {}
        for field in dataclasses.fields(data):
            value = getattr(data, field.name)
            if isinstance(value, (pd.Series, pd.DataFrame)) and len(value) == n:
                changes[field.name] = value.iloc[self.order].set_axis(pd.Index(self.ids), axis=0)
        scorer = getattr(data, "scorer", None)
        if scorer is not None:
            changes["scorer"] = renamed_scorer(scorer, pd.Series(self.ids, index=self.labels))
        return dataclasses.replace(data, **changes)

    def back(self, pred: Predictions) -> Predictions:
        """A prediction of handed rows by the run's labels, in the order of the run's rows it covers."""
        where = self._where(pred.index)
        keep = np.argsort(self.order[where], kind="stable")
        return dataclasses.replace(pred, values=np.asarray(pred.values)[keep], index=pd.Index(self.labels[where][keep]))

    def back_validation(self, validation: Validation | None) -> Validation | None:
        """The validation report of handed train rows on the axis of the run's train rows."""
        if validation is None:
            return None

        def run_axis(per_row: np.ndarray | None) -> np.ndarray | None:
            if per_row is None:
                return None
            per_row = np.asarray(per_row)
            out = np.empty_like(per_row)
            out[..., self.order] = per_row
            return out

        dropped = validation.dropped
        return dataclasses.replace(
            validation,
            oof=tuple(self.back(layer) for layer in validation.oof),
            fold_of=run_axis(validation.fold_of),
            fit_mask=run_axis(validation.fit_mask),
            dropped=None if dropped is None else np.sort(self.order[np.asarray(dropped, dtype=np.int64)]),
            pooled=None if validation.pooled is None else self.back(validation.pooled),
        )


def renamed_scorer(scorer: Any, ids: pd.Series) -> Any:
    """A Data Foundry row scorer whose rows are named by ``ids`` (the id per run label); a scorer that wraps one
    (``_scorer``) is renamed inside.

    Raises:
        TypeError: The scorer holds its rows in no frame this function knows.
        ValueError: The scorer is bound to rows that have no id.
    """
    rows = getattr(scorer, "rows", None)
    if isinstance(rows, pd.DataFrame) and dataclasses.is_dataclass(scorer):
        named = ids.reindex(rows.index)
        if named.isna().any():
            raise ValueError(f"the scorer is bound to {int(named.isna().sum())} rows the method is not given.")
        return dataclasses.replace(scorer, rows=rows.set_axis(pd.Index(named.to_numpy(dtype=np.int64)), axis=0))
    inner = getattr(scorer, "_scorer", None)
    if inner is not None:
        copy = object.__new__(type(scorer))
        copy.__dict__.update(scorer.__dict__)
        copy._scorer = renamed_scorer(inner, ids)
        return copy
    raise TypeError(f"the train side holds a {type(scorer).__name__}, whose rows cannot be renamed.")


class OnOpaqueRows:
    """A fitted method that predicts test rows handed in a random order under ids; it answers by the run's rows.

    Args:
        fitted: The method's fitted object, fitted on the train rows ``train_ids`` handed it.
        train_ids: The ids of the train rows.
        seed: Seeds the order and the ids of each prediction call.
    """

    def __init__(self, fitted: Any, train_ids: RowIds, seed: int):
        self._fitted, self._train_ids, self._seed = fitted, train_ids, seed
        self._test_ids: RowIds | None = None
        self.validation = train_ids.back_validation(fitted.validation)

    def predict(self, test: TestData) -> Predictions:
        """The method's prediction of ``test``, handed in a random order under ids after the train ids."""
        ids = RowIds.draw(test.X.index, self._seed, stream=TEST_STREAM, offset=len(self._train_ids))
        self._test_ids = ids
        return ids.back(self._fitted.predict(ids.hand(test)))

    def report(self) -> FitReport | None:
        """The method's report, with the test predictions of its children by the run's rows."""
        report = self._fitted.report() if hasattr(self._fitted, "report") else None
        children = getattr(report, "children_test", None)
        if not children or self._test_ids is None or not dataclasses.is_dataclass(report):
            return report
        return dataclasses.replace(report, children_test=tuple(self._test_ids.back(child) for child in children))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("_fitted", "_train_ids", "_seed", "_test_ids"):
            raise AttributeError(name)  # an object that is being copied or unpickled
        return getattr(self._fitted, name)


def fit_on_opaque_rows(fit: Any, train: TrainData, seed: int) -> tuple[OnOpaqueRows, RowIds]:
    """Fit a method on ``train`` handed in a random order under ids.

    Args:
        fit: Takes the handed train rows and returns the fitted method.
        train: The train rows as the run holds them.
        seed: Seeds the order and the ids; the run's data seed, so every method of a split sees the same ids.

    Returns:
        The fitted method, answering by the run's rows, and the ids of the train rows.
    """
    ids = RowIds.draw(train.X.index, seed)
    return OnOpaqueRows(fit(ids.hand(train)), ids, seed), ids
