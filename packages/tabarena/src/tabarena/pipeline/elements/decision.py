"""Decision rules: elements that turn a method's probabilities into labels, for metrics that take labels.

A decision rule has the shape of a calibrator (:class:`~tabarena.pipeline.elements.calibration.Calibrator`) and is
fitted and kept the same way (:func:`tabarena.pipeline.post.fit_post`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from tabarena.pipeline.element import element
from tabarena.pipeline.elements.calibration import Calibrator

if TYPE_CHECKING:
    from data_foundry.task import Predictions, Scorer, TaskInfo

DecisionRule = Calibrator
"""A decision rule has the shape of a calibrator; it turns probabilities into labels."""


@element("threshold", version=1)
@dataclass(frozen=True)
class Threshold:
    """Labels from probabilities, for metrics that take labels: a tuned threshold on a binary task, the most
    probable class otherwise.
    """

    min_rows: int = 500
    grid: int = 99
    """Thresholds tried on a binary task, evenly spaced inside (0, 1)."""
    acts_on: ClassVar[str | None] = "can-threshold"

    def triggered(self, info: TaskInfo, pred: Predictions, scorer: Scorer) -> bool:
        return info.problem_type != "regression" and info.metric.prediction == "label" and pred.kind == "proba"

    def fit(self, pred: Predictions, scorer: Scorer, info: TaskInfo) -> dict:
        state = {"classes": list(info.classes), "threshold": None}
        if len(info.classes) != 2:
            return state
        tried = np.linspace(0, 1, self.grid + 2)[1:-1]
        errors = np.array([scorer(self.transform(pred, {**state, "threshold": float(t)})) for t in tried])
        ties = np.flatnonzero(errors == errors.min())
        state["threshold"] = float(tried[ties[np.argmin(np.abs(tried[ties] - 0.5))]])
        return state

    def transform(self, pred: Predictions, state: dict) -> Predictions:
        classes = np.asarray(state["classes"])  # the dtype of the labels, so a metric sees them as it sees the target
        if state["threshold"] is None:
            picked = pred.values.argmax(axis=1)
        else:
            picked = (pred.values[:, 1] >= state["threshold"]).astype(int)
        return dataclasses.replace(pred, values=classes[picked], kind="label")


def threshold_can_change(info: TaskInfo) -> bool:
    """Whether a decision threshold can change the error of a task: a binary task whose metric takes labels.

    On every other task :class:`Threshold` is not tried, or gives the most probable class, the label a run takes
    without a decision rule.
    """
    return info.problem_type == "binary" and info.metric.prediction == "label"


def default_decision(pred: Predictions, info: TaskInfo) -> Predictions:
    """The most probable class as a label, for a metric that takes labels when no decision rule is kept."""
    return Threshold().transform(pred, {"classes": list(info.classes), "threshold": None})
