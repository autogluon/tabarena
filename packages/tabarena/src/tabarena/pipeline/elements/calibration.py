"""Calibration: an element that rescales a method's probabilities after the fit.

A calibrator is tried when it is triggered, fitted on validated rows with the task scorer, and kept only when it
lowers the error on rows it was not fitted on (:func:`tabarena.pipeline.post.fit_post`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from tabarena.pipeline.element import element

if TYPE_CHECKING:
    from data_foundry.task import Predictions, Scorer, TaskInfo

CLIP = 1e-15
"""A probability is clipped to this before its logarithm is taken."""


class Calibrator(Protocol):
    """Rescales probabilities. Tried when triggered, kept when it helps on rows it was not fitted on."""

    min_rows: int
    """Validated rows needed before it is tried."""

    def triggered(self, info: TaskInfo, pred: Predictions, scorer: Scorer) -> bool:
        """Whether the element is tried on ``pred``, the validated rows ``scorer`` is bound to."""
        ...

    def fit(self, pred: Predictions, scorer: Scorer, info: TaskInfo) -> object:
        """Fit on validated rows, with the scorer bound to them; returns the fitted state."""
        ...

    def transform(self, pred: Predictions, state: object) -> Predictions: ...


@element("temperature", version=1)
@dataclass(frozen=True)
class Temperature:
    """One temperature for all classes, fitted with the task scorer, for metrics that take probabilities.

    It is not tried on a binary task whose scorer reads the order of the predictions alone (ROC AUC or average
    precision with every row scored, ``Scorer.rank_only``): one temperature keeps the order of the probabilities
    of the positive class, so it cannot lower that error, and a search for it costs dozens of scorer calls.
    """

    min_rows: int = 500

    def triggered(self, info: TaskInfo, pred: Predictions, scorer: Scorer) -> bool:
        if info.problem_type == "regression" or info.metric.prediction != "proba" or pred.kind != "proba":
            return False
        return not (info.problem_type == "binary" and scorer.rank_only)

    def fit(self, pred: Predictions, scorer: Scorer, info: TaskInfo) -> float:
        from scipy.optimize import minimize_scalar

        best = minimize_scalar(
            lambda log_t: scorer(self.transform(pred, float(np.exp(log_t)))),
            bounds=(np.log(0.05), np.log(20.0)),
            method="bounded",
            options={"xatol": 1e-3},
        )
        temperature = float(np.exp(best.x))
        return temperature if best.fun < scorer(pred) else 1.0

    def transform(self, pred: Predictions, state: float) -> Predictions:
        if state == 1.0:
            return pred
        logits = np.log(np.clip(pred.values.astype(np.float64), CLIP, 1.0)) / state
        logits -= logits.max(axis=1, keepdims=True)
        scaled = np.exp(logits)
        return dataclasses.replace(pred, values=(scaled / scaled.sum(axis=1, keepdims=True)).astype(np.float32))
