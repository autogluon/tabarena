"""After the fit: the range a value prediction is held to, the check of a method's validation report, the pooled
validation prediction, calibration and the decision rule.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd

from tabarena.pipeline.element import element

if TYPE_CHECKING:
    from data_foundry.task import Predictions, Scorer, TaskInfo, TrainData

    from tabarena.method import Validation

CLIP = 1e-15
"""A probability is clipped to this before its logarithm is taken."""
CHECK_FOLDS = 5
"""Folds of the kept-or-not check when the validation has a single fold."""
BOUND_SPANS = 1.0
"""How far a value prediction may leave the range of the train targets, in spans of that range, on a task whose
target ships transformed (:class:`ValueBounds`)."""


@dataclass(frozen=True)
class ValueBounds:
    """The range a value prediction is held to on a regression task whose target ships transformed.

    Such a task is scored after the inverse of the transform (the exponential of a ``log`` target), and one
    prediction far outside the targets overflows there: the metric has no value and the record is invalid. The
    range is the one of the targets of the rows the method is given, widened by ``BOUND_SPANS`` of its span on each
    side, on the scale the target ships on, and narrowed at the top until the inverse of its end is a finite number.
    A finite prediction outside is moved to the nearest end. A prediction that is NaN or infinite stays as it is and
    fails the checks that follow, as it does on a task without a transform. A metric that reads only the order of
    the predictions is scored without the inverse, so its task has no range: moving values would tie them.
    """

    low: float
    high: float

    @classmethod
    def of(cls, train: TrainData) -> ValueBounds | None:
        """The range for the task of ``train``, from its targets; ``None`` for a task that needs none."""
        from data_foundry.metrics import INVERSE_TRANSFORMS, rank_only

        info = train.info
        if info.problem_type != "regression" or info.metric.target_transform == "identity" or rank_only(info.metric):
            return None
        targets = train.y.to_numpy(dtype=np.float64)
        low, high = float(np.nanmin(targets)), float(np.nanmax(targets))
        margin = BOUND_SPANS * ((high - low) or 1.0)
        inverse, above = INVERSE_TRANSFORMS[info.metric.target_transform], margin
        with np.errstate(over="ignore"):
            for _ in range(64):  # the widened end overflows only for targets near the largest float
                if np.isfinite(inverse(np.float64(high + above))):
                    break
                above /= 2
        return cls(low - margin, high + above)

    def hold(self, pred: Predictions) -> tuple[Predictions, int]:
        """``pred`` with the values outside the range moved to its ends, and how many were moved."""
        if pred.kind != "value":
            return pred, 0
        values = np.asarray(pred.values)
        outside = np.isfinite(values) & ((values < self.low) | (values > self.high))
        if not outside.any():
            return pred, 0
        held = np.where(outside, np.clip(values, self.low, self.high), values).astype(values.dtype)
        return dataclasses.replace(pred, values=held), int(outside.sum())

    def hold_validation(self, validation: Validation | None) -> tuple[Validation | None, int]:
        """A validation report with every layer and the pooled prediction held to the range, and the values moved."""
        if validation is None:
            return None, 0
        layers = [self.hold(layer) for layer in validation.oof]
        pooled, moved = (None, 0) if validation.pooled is None else self.hold(validation.pooled)
        moved += sum(count for _, count in layers)
        if not moved:
            return validation, 0
        return dataclasses.replace(validation, oof=tuple(layer for layer, _ in layers), pooled=pooled), moved


class HeldToRange:
    """A fitted method whose value predictions are held to a range; everything else is the method's own.

    The prediction of the children is held child by child, like the validation layers, and the prediction of the
    method after its own mean over the children. So the mean of the stored children can differ from the stored
    prediction where one child left the range.
    """

    def __init__(self, fitted: Any, bounds: ValueBounds):
        self._fitted, self._bounds = fitted, bounds
        self.validation, moved = bounds.hold_validation(fitted.validation)
        self.bounds_report = {"low": bounds.low, "high": bounds.high, "validation": moved, "test": 0}

    def predict(self, *args: Any, **kwargs: Any) -> Predictions:
        """The method's prediction, held to the range."""
        pred, moved = self._bounds.hold(self._fitted.predict(*args, **kwargs))
        self.bounds_report["test"] += moved
        return pred

    def _held_report(self, report: Any) -> Any:
        """A report of the method with the test predictions of its children held to the range."""
        children = getattr(report, "children_test", None)
        if not children or not dataclasses.is_dataclass(report):
            return report
        return dataclasses.replace(report, children_test=tuple(self._bounds.hold(child)[0] for child in children))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("_fitted", "_bounds"):  # an object that is being copied or unpickled
            raise AttributeError(name)
        value = getattr(self._fitted, name)
        if name == "report" and callable(value):
            return lambda *args, **kwargs: self._held_report(value(*args, **kwargs))
        return value


class HeldScorer:
    """A task scorer that holds value predictions to a range before it scores them; the rest is the scorer's own."""

    def __init__(self, scorer: Scorer, bounds: ValueBounds):
        self._scorer, self._bounds = scorer, bounds

    def __call__(self, pred: Predictions) -> float:
        return self._scorer(self._bounds.hold(pred)[0])

    def on(self, rows: np.ndarray) -> HeldScorer:
        """The same metric and range on ``rows``."""
        return HeldScorer(self._scorer.on(rows), self._bounds)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("_scorer", "_bounds"):
            raise AttributeError(name)
        return getattr(self._scorer, name)


def held_scorer(scorer: Scorer, train: TrainData) -> Scorer:
    """``scorer`` as a method uses it inside its fit: it scores what a run would store, held to the task's range,
    with TabArena's kernels where they compute the metric (:func:`~tabarena.metrics.task_scorer.fast_scorer`).
    """
    from tabarena.metrics.task_scorer import fast_scorer

    bounds = ValueBounds.of(train)
    scorer = fast_scorer(scorer)
    return scorer if bounds is None else HeldScorer(scorer, bounds)


def hold_to_range(fitted: Any, train: TrainData) -> Any:
    """``fitted`` as a run reads it: with its value predictions held to :class:`ValueBounds` of the task.

    The validation predictions, every later prediction and the test predictions of the children are held, so
    what a run checks, stores and scores, and what an ensemble of stored predictions averages, is within the
    range. A method that scores its own validation predictions inside its fit holds them to the same range
    there (the task scorer of ``tabarena.method.autogluon``, :func:`held_scorer` for a system). A task that
    needs no range gets ``fitted`` back as it is.
    """
    bounds = ValueBounds.of(train)
    return fitted if bounds is None else HeldToRange(fitted, bounds)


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


DecisionRule = Calibrator
"""A decision rule has the shape of a calibrator; it turns probabilities into labels."""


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


@element("threshold", version=1)
@dataclass(frozen=True)
class Threshold:
    """Labels from probabilities, for metrics that take labels: a tuned threshold on a binary task, the most
    probable class otherwise.
    """

    min_rows: int = 500
    grid: int = 99
    """Thresholds tried on a binary task, evenly spaced inside (0, 1)."""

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


def default_decision(pred: Predictions, info: TaskInfo) -> Predictions:
    """The most probable class as a label, for a metric that takes labels when no decision rule is kept."""
    return Threshold().transform(pred, {"classes": list(info.classes), "threshold": None})


def as_scored(pred: Predictions, info: TaskInfo) -> Predictions:
    """A raw output as the task's metric takes it: labels by the default decision when the metric takes labels."""
    if pred.kind == "proba" and info.metric.prediction == "label":
        return default_decision(pred, info)
    return pred


@dataclass(frozen=True)
class FittedPost:
    """Calibration and the decision rule as fitted, or left out."""

    steps: tuple[tuple[Any, object], ...] = ()
    """The kept elements with their fitted state, calibration first."""
    params: dict = field(default_factory=dict)
    """Per kept element: its fitted state, as the record stores it."""
    report: dict = field(default_factory=dict)
    """Per element: triggered, kept, rows used, validation error before and after."""
    info: Any = None

    def transform(self, pred: Predictions) -> Predictions:
        """The final prediction: the kept elements applied in order, then labels when the metric takes them."""
        for step, state in self.steps:
            pred = step.transform(pred, state)
        if self.info is not None and self.info.metric.prediction == "label" and pred.kind == "proba":
            pred = default_decision(pred, self.info)
        return pred


def fit_post(
    calibration: Calibrator | None,
    decision: DecisionRule | None,
    validation: Validation | None,
    train: TrainData,
    *,
    seed: int = 0,
) -> FittedPost:
    """Fit calibration and the decision rule on the validated rows, and keep each one only when it helps.

    An element is kept when it lowers the task error on validated rows it was not fitted on: it is fitted on
    the rows of all validation folds but one and scored on the last, in turn. A kept element is then fitted
    on all validated rows. The task metric is computed with TabArena's kernels where they compute it
    (:func:`~tabarena.metrics.task_scorer.fast_scorer`): a temperature search calls it dozens of times.
    """
    from tabarena.metrics.task_scorer import fast_scorer

    info, steps, params, report = train.info, [], {}, {}
    if validation is None:
        skipped = {"triggered": False, "kept": False, "why": "the method reported no validation"}
        report = {name: skipped for name, step in (("calibration", calibration), ("decision", decision)) if step}
        return FittedPost(report=report, info=info)
    pred = pooled_oof(validation)
    scorer = fast_scorer(train.scorer.on(pred.index))
    parts = _check_parts(validation, train, pred.index, seed)
    for name, step in (("calibration", calibration), ("decision", decision)):
        if step is None:
            continue
        entry = {"triggered": False, "kept": False, "rows": len(pred.index)}
        report[name] = entry
        if not step.triggered(info, pred, scorer):
            entry["why"] = "the metric and the prediction do not call for it"
            continue
        if len(pred.index) < step.min_rows:
            entry["why"] = f"fewer than {step.min_rows} validated rows"
            continue
        entry["triggered"] = True
        crossed = pred if pred.kind != "proba" or info.metric.prediction != "label" else default_decision(pred, info)
        before = float(scorer(crossed))
        values = None
        for part in np.unique(parts):
            inside = parts == part
            state = step.fit(_rows(pred, ~inside), scorer.on(pred.index[~inside]), info)
            out = step.transform(_rows(pred, inside), state)
            if values is None:
                values = np.empty((len(pred.index), *out.values.shape[1:]), dtype=out.values.dtype)
            values[inside] = out.values
        after = float(scorer(dataclasses.replace(pred, values=values, kind=out.kind)))
        entry.update(error_before=before, error_after=after, kept=after < before)
        if entry["kept"]:
            state = step.fit(pred, scorer, info)
            steps.append((step, state))
            params[name] = state
            pred = step.transform(pred, state)
    return FittedPost(tuple(steps), params, report, info)


def validation_error(post: FittedPost, pooled: Predictions, train: TrainData) -> float:
    """The validation error of what a run predicts with.

    For a kept calibrator or decision rule this is its error on rows it was not fitted on, from the check that
    kept it. Otherwise it is the error of the pooled validation predictions, as labels when the metric takes
    labels.

    Args:
        post: Calibration and the decision rule as fitted on these predictions.
        pooled: The pooled validation prediction (:func:`pooled_oof`).
        train: The rows of the fit, with the scorer bound to them.
    """
    from tabarena.metrics.task_scorer import fast_scorer

    kept = [entry for entry in post.report.values() if entry.get("kept")]
    if kept:
        return float(kept[-1]["error_after"])
    pooled = as_scored(pooled, train.info)
    return float(fast_scorer(train.scorer.on(np.asarray(pooled.index)))(pooled))


def stored_post(
    calibration: Calibrator | None, decision: DecisionRule | None, params: dict[str, Any], info: TaskInfo
) -> FittedPost:
    """Calibration and the decision rule of a finished run, from the fitted states its record stores.

    Args:
        calibration: The calibrator of the run's pipeline.
        decision: The decision rule of the run's pipeline.
        params: Per kept element its fitted state (``FittedPost.params``), as read back from JSON.
        info: The task's info.

    Raises:
        ValueError: The states name an element the pipeline does not have.
    """
    elements = {"calibration": calibration, "decision": decision}
    unknown = sorted(name for name in params if elements.get(name) is None)
    if unknown:
        raise ValueError(f"a record stores a fitted {unknown}, and its pipeline has no such element.")
    steps = tuple((step, params[name]) for name, step in elements.items() if name in params)
    return FittedPost(steps, dict(params), {}, info)


def pooled_oof(validation: Validation) -> Predictions:
    """One validation prediction per validated row: the stored pooled array, else the mean of the layers.

    The mean is the reduction ``ag_pooled``: the layers are summed in repeat order in float64 and divided by
    the number of layers that hold the row. Rows are in ascending order of their index.
    """
    if validation.pooled is not None:
        return validation.pooled
    layers = validation.oof
    if len(layers) == 1:
        return layers[0]
    index = layers[0].index
    for layer in layers[1:]:
        index = index.union(layer.index)
    total = np.zeros((len(index), *layers[0].values.shape[1:]), dtype=np.float64)
    count = np.zeros(len(index), dtype=np.int64)
    for layer in layers:
        at = index.get_indexer(layer.index)
        total[at] += layer.values
        count[at] += 1
    divisor = count[:, None] if total.ndim == 2 else count
    return dataclasses.replace(layers[0], values=(total / divisor).astype(np.float32), index=index)


def check_validation(validation: Validation | None, train: TrainData) -> None:
    """Check what a method reports about its validation against the train rows.

    Raises:
        ValueError: A layer names rows outside train or names a row twice, a layer and ``fold_of`` disagree
            on which rows a repeat validated, a prediction is missing or not finite, a probability array has
            the wrong number of classes, a dropped row is validated, or a model validated rows of a group or
            unit that it also fitted.
    """
    if validation is None:
        return
    n, labels = len(train.y), train.y.index
    fold_of = np.asarray(validation.fold_of)
    if fold_of.shape != (len(validation.oof), n):
        raise ValueError(f"fold_of has shape {fold_of.shape}, expected {(len(validation.oof), n)}.")
    dropped = np.zeros(n, dtype=bool)
    if validation.dropped is not None:
        dropped[validation.dropped] = True
    if (fold_of[:, dropped] >= 0).any():
        raise ValueError("A dropped row has a validation prediction.")
    n_classes = None if train.info.classes is None else len(train.info.classes)
    for r, layer in enumerate(validation.oof):
        if not layer.index.is_unique or not layer.index.isin(labels).all():
            raise ValueError(f"Layer {r} names a row twice, or a row that is not a train row.")
        if not np.array_equal(np.sort(labels.get_indexer(layer.index)), np.flatnonzero(fold_of[r] >= 0)):
            raise ValueError(f"Layer {r} and fold_of disagree on the rows that repeat {r} validated.")
        if len(layer.values) != len(layer.index):
            raise ValueError(f"Layer {r} has {len(layer.values)} predictions for {len(layer.index)} rows.")
        if layer.kind == "proba" and (layer.values.ndim != 2 or layer.values.shape[1] != n_classes):
            raise ValueError(f"Layer {r} has shape {layer.values.shape} for a task with {n_classes} classes.")
        if layer.kind != "label" and not np.isfinite(layer.values).all():
            raise ValueError(f"Layer {r} holds a prediction that is not finite.")
    keys = [pd.factorize(s.to_numpy(), use_na_sentinel=False)[0] for s in (train.groups, train.units) if s is not None]
    if not keys:
        return
    for r in range(len(fold_of)):
        for model in np.unique(fold_of[r][fold_of[r] >= 0]):
            validated = fold_of[r] == model
            if validation.fit_mask is not None:
                fitted = np.asarray(validation.fit_mask[model], dtype=bool)
            else:
                fitted = ~validated & ~dropped
            for key in keys:
                if np.isin(key[validated], key[fitted]).any():
                    raise ValueError(f"Model {model} validated rows of a group or unit that it also fitted.")


def _rows(pred: Predictions, mask: np.ndarray) -> Predictions:
    return dataclasses.replace(pred, values=pred.values[mask], index=pred.index[mask])


def _check_parts(validation: Validation, train: TrainData, index: pd.Index, seed: int) -> np.ndarray:
    """Per validated row, the part it is held out in for the kept-or-not check.

    These are the models that validated the rows in the first repeat. A validation with one model (a
    holdout) gets ``CHECK_FOLDS`` seeded parts instead, with groups and units kept whole.
    """
    at = train.y.index.get_indexer(index)
    parts = np.asarray(validation.fold_of)[0][at]
    if len(np.unique(parts[parts >= 0])) >= 2 and (parts >= 0).all():
        return parts
    keys = train.groups if train.groups is not None else train.units
    codes = np.arange(len(at)) if keys is None else pd.factorize(keys.to_numpy()[at], use_na_sentinel=False)[0]
    order = np.random.default_rng(seed).permutation(codes.max() + 1)
    return order[codes] % CHECK_FOLDS
