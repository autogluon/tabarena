"""The task metric of a Data Foundry task, computed with TabArena's kernels.

A run and a simulation call the scorer of a task many times on the same rows: early stopping and model selection
inside a fit, the search for a temperature or a threshold, and the greedy selection of an ensemble. Data Foundry
computes its metrics with scikit-learn, which checks its inputs and finds the classes again on every call.
:func:`fast_scorer` wraps the scorer of a task (:class:`~data_foundry.task.RowScorer`) so that the metric is
computed with array arithmetic on the truth and weights of its rows, prepared once:

* ROC AUC with the exact radix kernel of ``tabarena.metrics._cpp_metrics`` (float32 scores, no weight), and with a
  sort in numpy otherwise;
* log loss from the probability of the true class, in numpy;
* RMSE with the fused C++ kernel (no weight), and in numpy with a weight; on a target that ships transformed, after
  the inverse of the transform, as Data Foundry scores it.

Each kernel gives the value of Data Foundry's metric up to the rounding of a sum (about 1e-15 relative). A task
whose metric is another one, or reads columns other than a row weight, or is scored per group, keeps its own
scorer. So does every prediction the kernels do not score: another kind or shape, rows in another order, a value
the task's scorer refuses (a probability outside [0, 1], NaN). The wrapped scorer then scores it or raises as it
does without the kernels. The kernels do not repeat the warning Data Foundry gives for probabilities that do not
sum to one.

The test score a run records stays :meth:`Split.score <data_foundry.task.Split.score>`: it is computed once per
split and defines the score of the record.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable

    from data_foundry.task import Predictions, Scorer

KERNEL_METRICS = {"roc_auc": "proba", "log_loss": "proba", "rmse": "value"}
"""The metrics the kernels compute, with the kind of prediction each takes."""
_EPS = float(np.finfo(np.float64).eps)
"""Where log loss clips a probability: scikit-learn's ``eps`` for float64, as Data Foundry computes it."""


@lru_cache(maxsize=1)
def _cpp() -> Any:
    """The C++ kernels, or ``None`` where they cannot be compiled (no g++, a read-only install): numpy then."""
    try:
        from tabarena.metrics._cpp_metrics import CppMetrics

        return CppMetrics()
    except (OSError, ValueError, AttributeError, AssertionError) as e:
        warnings.warn(
            f"The C++ metric kernels are not available ({type(e).__name__}: {e}); the task scorer uses numpy.",
            stacklevel=2,
        )
        return None


def _cpp_for(variable: str) -> Any:
    """The C++ kernels unless ``variable`` (``TABARENA_SKIP_FAST_ROC_AUC``, ``TABARENA_SKIP_FAST_RMSE``) is set."""
    return None if os.environ.get(variable, "0") == "1" else _cpp()


def binary_auc(positive: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None) -> float:
    """The area under the ROC curve of ``score`` for the rows where ``positive`` holds, in one sort.

    It is the weight of the pairs of a positive and a negative row that the score orders right, a tied pair counted
    half, over the weight of all such pairs; a pair weighs the product of its rows' weights. That is the trapezoid
    rule over the distinct scores, the value of ``sklearn.metrics.roc_auc_score`` with ``sample_weight``. NaN when
    the positive or the negative rows carry no weight.
    """
    order = np.argsort(score, kind="stable")
    score, positive = score[order], positive[order]
    last = np.flatnonzero(np.concatenate([score[1:] != score[:-1], [True]]))  # the last row of every tied run
    if weight is None:
        pos = np.cumsum(positive)[last].astype(np.float64)
        neg = (last + 1) - pos
    else:
        weight = weight[order]
        pos = np.cumsum(np.where(positive, weight, 0.0))[last]
        neg = np.cumsum(np.where(positive, 0.0, weight))[last]
    if pos[-1] <= 0 or neg[-1] <= 0:
        return float("nan")
    in_run, negative_in_run = np.diff(pos, prepend=0.0), np.diff(neg, prepend=0.0)
    return float(np.sum(in_run * (neg - 0.5 * negative_in_run)) / (pos[-1] * neg[-1]))


def log_loss_of_true_class(true_class: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Log loss from the probability each row gives its true class: ``-log`` of it clipped to ``[eps, 1 - eps]``,
    averaged with the optional weights.
    """
    return float(np.average(-np.log(np.clip(true_class, _EPS, 1.0 - _EPS)), weights=weight))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray, weight: np.ndarray | None = None) -> float:
    """RMSE of float64 arrays, the rows weighted by the optional weights; the fused C++ kernel without a weight."""
    cpp = None if weight is not None else _cpp_for("TABARENA_SKIP_FAST_RMSE")
    if cpp is not None:
        return float(cpp.rmse(y_true, y_pred))
    return float(np.sqrt(np.average((y_true - y_pred) ** 2, weights=weight)))


@dataclass(frozen=True, eq=False)
class TaskKernel:
    """The metric of a task on the rows of its scorer, as array arithmetic with the truth and weights prepared.

    Attributes:
        metric: ``roc_auc``, ``log_loss`` or ``rmse``.
        truth: Whether a row is positive (ROC AUC), the position of its class among the task's classes (log
            loss), or its target on the scale the metric is computed on (RMSE).
        weight: The row weight the metric reads, or ``None``.
        n_classes: The task's classes; ``None`` for RMSE.
        inverse: The inverse of the target's transform, applied to a predicted value; ``None`` for no transform.
        optimum: The best score of the metric.
        greater_is_better: Whether a higher score is better.
    """

    metric: str
    truth: np.ndarray
    weight: np.ndarray | None
    n_classes: int | None
    inverse: Callable[[np.ndarray], np.ndarray] | None
    optimum: float
    greater_is_better: bool

    @classmethod
    def of(cls, scorer: Any) -> TaskKernel | None:
        """The kernel of a :class:`~data_foundry.task.RowScorer`; ``None`` where the kernels do not compute its
        metric, where the task's scorer refuses its rows (it then raises on every call, as before), or for a
        subclass, which may change what a call does (count it, hold its values to a range).
        """
        from data_foundry.metrics import metric_optimum
        from data_foundry.task import RowScorer

        if type(scorer) is not RowScorer or not _computes(scorer):
            return None
        spec = scorer.info.metric
        try:
            weight = _row_weight(scorer)
            if spec.name == "rmse":
                (truth, inverse), n_classes = _value_truth(scorer), None
            else:
                (truth, n_classes), inverse = _class_truth(scorer), None
        except _RefusedError:
            return None
        return cls(
            metric=spec.name,
            truth=np.ascontiguousarray(truth),
            weight=weight,
            n_classes=n_classes,
            inverse=inverse,
            optimum=float(metric_optimum(spec)),
            greater_is_better=bool(spec.greater_is_better),
        )

    def __len__(self) -> int:
        return len(self.truth)

    def error_of_score(self, score: float) -> float:
        """The error of a score: its distance to the metric's optimum, as the task's scorer gives it."""
        return self.optimum - score if self.greater_is_better else score - self.optimum

    def error(self, values: np.ndarray) -> float | None:
        """The error of predictions of the bound rows, in their order; ``None`` where the kernels do not score them.

        Args:
            values: Probabilities with one column per class (one column, of the positive class, is taken for a
                binary task), or values. The values are read as Data Foundry reads them: float64, except that a
                float32 ROC AUC score is sorted as float32 (both orders are the same).
        """
        values = np.asarray(values)
        if len(values) != len(self.truth) or values.dtype.kind != "f":
            return None
        if self.metric == "roc_auc":
            score = self._auc(values)
        elif self.metric == "log_loss":
            true_class = self.true_class(values)
            score = None if true_class is None else log_loss_of_true_class(true_class, self.weight)
        else:
            score = self._rmse(values)
        return None if score is None else self.error_of_score(score)

    def true_class(self, values: np.ndarray, *, many: bool = False) -> np.ndarray | None:
        """The probability each row gives its true class, as float64; ``None`` for probabilities the task's scorer
        refuses (outside [0, 1], NaN) or of another shape.

        Args:
            values: Probabilities of one prediction, ``(rows, classes)``, or of the positive class of a binary task,
                ``(rows,)``. With ``many``, of several predictions: ``(predictions, rows, classes)`` or
                ``(predictions, rows)``, which gives ``(predictions, rows)``.
            many: ``values`` hold several predictions.
        """
        rows_axis = int(many)
        if values.ndim not in (rows_axis + 1, rows_axis + 2) or values.shape[rows_axis] != len(self.truth):
            return None
        one_column = values.ndim == rows_axis + 1
        if (self.n_classes != 2) if one_column else (values.shape[-1] != self.n_classes):
            return None
        if not values.size or not (values.min() >= 0 and values.max() <= 1):  # the comparison is False for NaN
            return None
        if one_column:
            positive = values.astype(np.float64)
            return np.where(self.truth == 1, positive, 1.0 - positive)
        codes = self.truth.reshape((1,) * rows_axis + (-1, 1))
        return np.take_along_axis(values, codes, axis=-1)[..., 0].astype(np.float64)

    def error_of_true_class(self, true_class: np.ndarray) -> float:
        """The log loss error of the probabilities of the true class, as :meth:`true_class` gives them; unchecked."""
        return self.error_of_score(log_loss_of_true_class(true_class, self.weight))

    def _auc(self, values: np.ndarray) -> float | None:
        if values.ndim == 2:
            if values.shape[1] != 2:
                return None
            values = values[:, 1]
        elif values.ndim != 1:
            return None
        if self.truth.all() or not self.truth.any():
            return None  # one class: the task's scorer gives NaN, or raises first on a NaN prediction
        cpp = None if self.weight is not None else _cpp_for("TABARENA_SKIP_FAST_ROC_AUC")
        if cpp is not None and values.dtype == np.float32:
            auc = cpp.roc_auc_score_exact(self.truth, values)
            if auc >= 0:  # else a negative or non-finite score, which numpy scores or the task's scorer refuses
                return float(auc)
        score = values.astype(np.float64)
        if not np.isfinite(score).all():
            return None
        return binary_auc(self.truth, score, self.weight)

    def _rmse(self, values: np.ndarray) -> float | None:
        if values.ndim != 1:
            return None
        pred = values.astype(np.float64)
        if self.inverse is not None:
            if not np.isfinite(pred).all():
                return None
            with np.errstate(over="ignore"):
                pred = self.inverse(pred)
        rmse = root_mean_squared_error(self.truth, np.ascontiguousarray(pred), self.weight)
        return rmse if np.isfinite(rmse) else None


class _RefusedError(Exception):
    """The task's scorer refuses its rows and raises on every call, so the kernels leave them to it."""


def _computes(scorer: Any) -> bool:
    """Whether the kernels compute the metric of ``scorer``: ROC AUC, log loss or RMSE, without a parameter or an
    input other than a row weight, scored per row, with an optimum to measure the error from.
    """
    from data_foundry.metrics import metric_optimum

    spec, roles = scorer.info.metric, scorer.info.column_roles
    return (
        KERNEL_METRICS.get(spec.name) == spec.prediction
        and not dict(spec.params or {})
        and not set(dict(spec.inputs or {})) - {"weight"}
        and not (roles.group and scorer.scoring.prediction_unit == "group")
        and metric_optimum(spec) is not None
    )


def _row_weight(scorer: Any) -> np.ndarray | None:
    """The row weight the metric reads, checked as Data Foundry checks it; ``None`` for a metric without one."""
    column = dict(scorer.info.metric.inputs or {}).get("weight")
    if column is None:
        return None
    try:
        weight = scorer.rows[column].to_numpy(dtype=np.float64)
    except (KeyError, TypeError, ValueError) as e:
        raise _RefusedError from e
    if not np.isfinite(weight).all() or (weight < 0).any() or weight.sum() <= 0:
        raise _RefusedError
    return weight


def _value_truth(scorer: Any) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray] | None]:
    """The targets of a regression task on the scale the metric is computed on, and the inverse that takes a
    predicted value there (``None`` for a target that ships as it is).
    """
    from data_foundry.metrics import INVERSE_TRANSFORMS

    info = scorer.info
    if info.problem_type != "regression":
        raise _RefusedError
    try:
        truth = scorer.rows[info.target].to_numpy().astype(np.float64)
    except (TypeError, ValueError) as e:
        raise _RefusedError from e
    transform, inverse = info.metric.target_transform or "identity", None
    if transform != "identity":
        if transform not in INVERSE_TRANSFORMS:
            raise _RefusedError
        inverse = INVERSE_TRANSFORMS[transform]
        with np.errstate(over="ignore"):
            truth = inverse(truth)
    if not np.isfinite(truth).all():
        raise _RefusedError
    return truth, inverse


def _class_truth(scorer: Any) -> tuple[np.ndarray, int]:
    """Whether a row is positive (ROC AUC) or the position of its class (log loss), and the number of classes."""
    info = scorer.info
    if info.classes is None:
        raise _RefusedError
    classes = pd.Index(list(info.classes))
    if not classes.is_unique or len(classes) < 2:
        raise _RefusedError
    codes = classes.get_indexer(scorer.rows[info.target].to_numpy())
    if (codes < 0).any() or (info.metric.name == "roc_auc" and len(classes) != 2):
        raise _RefusedError
    return (codes == 1, 2) if info.metric.name == "roc_auc" else (codes.astype(np.int64), len(classes))


class FastScorer:
    """A task scorer whose metric TabArena's kernels compute: the errors of the scorer it wraps, faster.

    It is a :class:`~data_foundry.task.Scorer`: called with predictions of its rows it gives their error, and
    :meth:`on` binds it to a subset of them. Everything else (``rows``, ``info``, ``n_units``, ``reference``) is
    the wrapped scorer's. A prediction the kernels do not score goes to the wrapped scorer.

    Args:
        scorer: The task's scorer.
        kernel: Its kernel (:meth:`TaskKernel.of`).
    """

    def __init__(self, scorer: Any, kernel: TaskKernel):
        self.scorer, self.kernel = scorer, kernel
        self._seen: pd.Index | None = None

    def __call__(self, pred: Predictions) -> float:
        """The error of ``pred`` on the bound rows, lower is better."""
        if self._takes(pred):
            error = self.kernel.error(pred.values)
            if error is not None:
                return float(error)
        return self.scorer(pred)

    def _takes(self, pred: Predictions) -> bool:
        """Whether ``pred`` is an array of the metric's kind and shape for the bound rows, in their order."""
        values = pred.values
        if not isinstance(values, np.ndarray) or pred.kind != self.scorer.info.metric.prediction:
            return False
        if pred.kind == "proba" and (values.ndim != 2 or values.shape[1] != self.kernel.n_classes):
            return False  # the task's scorer takes one column per class
        return self._same(pred)

    def _same(self, pred: Predictions) -> bool:
        """Whether ``pred`` names the bound rows in their order; an index seen before is not compared again."""
        index = pred.index
        if index is self._seen:
            return True
        if not index.equals(self.scorer.index):
            return False
        self._seen = index
        return True

    def on(self, rows: np.ndarray) -> Scorer:
        """The same metric on ``rows``, a subset of the bound rows."""
        return fast_scorer(self.scorer.on(rows))

    @property
    def rank_only(self) -> bool:
        return self.scorer.rank_only

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("scorer", "kernel", "_seen"):
            raise AttributeError(name)
        return getattr(self.scorer, name)

    def __getstate__(self) -> dict:
        return {"scorer": self.scorer}

    def __setstate__(self, state: dict) -> None:
        self.scorer = state["scorer"]
        self.kernel = TaskKernel.of(self.scorer)
        self._seen = None

    def __repr__(self) -> str:
        return f"FastScorer({self.kernel.metric}, {len(self.kernel):,} rows)"


def fast_scorer(scorer: Scorer) -> Scorer:
    """``scorer`` with its metric computed by TabArena's kernels where they compute it, else ``scorer`` itself.

    Wrapping twice, or wrapping another scorer (one that counts its calls, one that holds values to a range), gives
    it back as it is.
    """
    if isinstance(scorer, FastScorer):
        return scorer
    kernel = TaskKernel.of(scorer)
    return scorer if kernel is None else FastScorer(scorer, kernel)
