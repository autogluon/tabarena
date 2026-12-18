"""The task metric computed with TabArena's kernels gives the errors of the task's own scorer."""

from __future__ import annotations

import dataclasses
import pickle
import re

import numpy as np
import pytest
from data_foundry.metrics import METRICS
from data_foundry.schema import MetricSpec
from data_foundry.task import Predictions, Task
from sklearn.metrics import roc_auc_score

from tabarena.metrics.task_scorer import FastScorer, TaskKernel, fast_scorer
from tests.tabarena.run.helpers import toy_frame


def _spec(name: str, *, weight: str | None = None, transform: str = "identity") -> MetricSpec:
    registered = METRICS[name]
    return MetricSpec(
        name=name,
        kind=registered.kind,
        prediction="value" if name == "rmse" else "proba",
        greater_is_better=registered.greater_is_better,
        origin="context",
        params={},
        inputs={"weight": weight} if weight else {},
        reason="A toy task.",
        target_transform=transform,
    )


def _train(tmp_path, problem: str, metric, *, n: int = 1200, seed: int = 0, **roles):
    frame = toy_frame(n, problem=problem, seed=seed).assign(w=np.random.default_rng(seed).random(n) * 3)
    if problem == "regression" and getattr(metric, "target_transform", "identity") == "log":
        frame["y"] = np.log1p(np.abs(frame["y"]))  # a positive target that ships as its logarithm
    rows = np.arange(n)
    splits = [(rows[rows % 3 != k], rows[rows % 3 == k]) for k in range(3)]
    task = Task.from_frame(
        frame,
        target="y",
        metric=metric,
        splits=splits,
        name="toy",
        path=tmp_path / "task",
        problem_type=problem,
        **roles,
    )
    split = task.split(0, 0)
    return split.train(split.train_index().default_rows)


def _prediction(scorer, dtype, seed: int = 1) -> Predictions:
    rng, info = np.random.default_rng(seed), scorer.info
    n = len(scorer.index)
    if info.problem_type == "regression":
        values = scorer.rows[info.target].to_numpy(dtype=float) + rng.normal(scale=0.5, size=n)
        return Predictions(values.astype(dtype), kind="value", index=scorer.index)
    values = rng.dirichlet(np.full(len(info.classes), 0.4), size=n)
    return Predictions(values.astype(dtype), kind="proba", index=scorer.index)


CASES = [
    ("binary", "roc_auc", None, "identity"),
    ("binary", "roc_auc", "w", "identity"),
    ("binary", "log_loss", None, "identity"),
    ("multiclass", "log_loss", None, "identity"),
    ("multiclass", "log_loss", "w", "identity"),
    ("regression", "rmse", None, "identity"),
    ("regression", "rmse", "w", "identity"),
    ("regression", "rmse", None, "log"),
]


@pytest.mark.parametrize(("problem", "name", "weight", "transform"), CASES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_kernels_give_the_errors_of_the_task_scorer(tmp_path, problem, name, weight, transform, dtype):
    scorer = _train(tmp_path, problem, _spec(name, weight=weight, transform=transform)).scorer
    fast = fast_scorer(scorer)
    assert isinstance(fast, FastScorer)
    for seed in range(3):
        pred = _prediction(scorer, dtype, seed)
        assert fast(pred) == pytest.approx(scorer(pred), rel=1e-12, abs=1e-15)
    rows = scorer.index[::2]
    pred = _prediction(scorer.on(rows), dtype)
    assert isinstance(fast.on(rows), FastScorer)
    assert fast.on(rows)(pred) == pytest.approx(scorer.on(rows)(pred), rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("skip", ["TABARENA_SKIP_FAST_ROC_AUC", "TABARENA_SKIP_FAST_RMSE"])
def test_numpy_gives_the_same_errors_where_the_cpp_kernels_are_skipped(tmp_path, monkeypatch, skip):
    monkeypatch.setenv(skip, "1")
    problem, name = ("binary", "roc_auc") if "ROC" in skip else ("regression", "rmse")
    scorer = _train(tmp_path, problem, name).scorer
    for dtype in (np.float32, np.float64):
        pred = _prediction(scorer, dtype)
        assert fast_scorer(scorer)(pred) == pytest.approx(scorer(pred), rel=1e-12)


def test_roc_auc_ties_only_equal_scores(tmp_path):
    """A confident model gives many probabilities below 1e-4. The legacy kernel ties those closer than 2^-23 and
    is off by up to 1e-5; the task scorer's kernel sorts every bit of the float and is not.
    """
    from tabarena.metrics._cpp_metrics import CppMetrics

    rng = np.random.default_rng(0)
    truth = rng.random(5000) < 0.05
    proba = (1 / (1 + np.exp(-rng.normal(-10 + 3 * truth, 3)))).astype(np.float32)
    proba[:500] = np.round(proba[:500], 3)  # and some ties
    expected = roc_auc_score(truth, proba.astype(np.float64))
    cpp = CppMetrics()
    assert abs(cpp.roc_auc_score(truth, proba) - expected) > 1e-6
    assert cpp.roc_auc_score_exact(truth, proba) == pytest.approx(expected, rel=1e-14)

    kernel = TaskKernel(
        metric="roc_auc", truth=truth, weight=None, n_classes=2, inverse=None, optimum=1.0, greater_is_better=True
    )
    assert kernel.error(proba) == pytest.approx(1 - expected, rel=1e-13)
    assert kernel.error(proba.astype(np.float64)) == pytest.approx(1 - expected, rel=1e-13)
    assert cpp.roc_auc_score_exact(truth[:2], np.array([-0.5, 0.5], dtype=np.float32)) == -1.0
    assert cpp.roc_auc_score_exact(truth[:2], np.array([np.nan, 0.5], dtype=np.float32)) == -2.0
    assert kernel.error(np.full(5000, np.nan, dtype=np.float32)) is None  # the task scorer raises on it


def test_a_prediction_the_kernels_do_not_take_goes_to_the_task_scorer(tmp_path):
    scorer = _train(tmp_path, "multiclass", "log_loss").scorer
    fast = fast_scorer(scorer)
    pred = _prediction(scorer, np.float32)
    for wrong in (np.nan, 1.5, -0.1):
        values = pred.values.copy()
        values[3, 1] = wrong
        bad = Predictions(values, kind="proba", index=pred.index)
        with pytest.raises(ValueError) as raised:
            scorer(bad)
        with pytest.raises(ValueError, match=re.escape(str(raised.value))):
            fast(bad)
    with pytest.raises(ValueError, match="one column per class"):
        fast(Predictions(pred.values[:, :2], kind="proba", index=pred.index))
    reordered = Predictions(pred.values[::-1], kind="proba", index=pred.index[::-1])
    assert fast(reordered) == pytest.approx(scorer(reordered), rel=1e-12)


def test_a_task_the_kernels_do_not_compute_keeps_its_scorer(tmp_path):
    assert fast_scorer(_train(tmp_path / "f1", "binary", "f1").scorer).__class__.__name__ == "RowScorer"
    grouped = _train(tmp_path / "grouped", "binary", "roc_auc", group="c").scorer
    assert isinstance(fast_scorer(grouped), FastScorer), "scored per row, a grouped task is one the kernels compute"
    per_group = dataclasses.replace(grouped, scoring=dataclasses.replace(grouped.scoring, prediction_unit="group"))
    assert fast_scorer(per_group) is per_group

    class Counting:
        def __call__(self, pred):
            return 0.0

    counting = Counting()
    assert fast_scorer(counting) is counting


def test_one_class_has_no_roc_auc(tmp_path):
    scorer = _train(tmp_path, "binary", "roc_auc").scorer
    one = scorer.index[scorer.rows["y"].to_numpy() == 1]
    pred = _prediction(scorer.on(one), np.float32)
    assert np.isnan(scorer.on(one)(pred)) and np.isnan(fast_scorer(scorer).on(one)(pred))


def test_the_fast_scorer_is_the_task_scorer_in_all_else(tmp_path):
    scorer = _train(tmp_path, "binary", _spec("roc_auc", weight="w")).scorer
    fast = fast_scorer(scorer)
    assert fast_scorer(fast) is fast
    assert fast.rank_only == scorer.rank_only and fast.n_units == scorer.n_units and fast.info == scorer.info
    assert fast.rows is scorer.rows and fast.reference() == scorer.reference()
    again = pickle.loads(pickle.dumps(fast))
    assert isinstance(again, FastScorer) and again.kernel is not None
    pred = _prediction(scorer, np.float32)
    assert again(pred) == fast(pred)
    assert len(pickle.dumps(fast)) < 1.2 * len(pickle.dumps(scorer)), "the kernel's arrays are not pickled"


def test_a_scorer_that_changes_what_a_call_does_is_not_wrapped(tmp_path):
    scorer = _train(tmp_path, "binary", "roc_auc").scorer
    calls = []

    @dataclasses.dataclass(frozen=True, eq=False)
    class Counting(type(scorer)):
        def score(self, pred):
            calls.append(len(pred.index))
            return super().score(pred)

    counting = Counting(info=scorer.info, scoring=scorer.scoring, rows=scorer.rows)
    assert fast_scorer(counting) is counting and TaskKernel.of(counting) is None
    fast_scorer(counting)(_prediction(scorer, np.float32))
    assert calls == [len(scorer.index)]


def test_log_loss_reads_the_true_class_of_many_predictions(tmp_path):
    scorer = _train(tmp_path, "multiclass", _spec("log_loss", weight="w")).scorer
    kernel = fast_scorer(scorer).kernel
    many = np.stack([_prediction(scorer, np.float32, seed).values for seed in range(4)])
    true_class = kernel.true_class(many, many=True)
    assert true_class.shape == (4, len(scorer.index)) and true_class.dtype == np.float64
    for one, values in zip(true_class, many, strict=True):
        expected = scorer(Predictions(values, kind="proba", index=scorer.index))
        assert kernel.error_of_true_class(one) == pytest.approx(expected, rel=1e-12)
    binary = fast_scorer(_train(tmp_path / "b", "binary", "log_loss").scorer)
    positive = np.random.default_rng(0).random((3, len(binary.index))).astype(np.float32)
    for one, p in zip(binary.kernel.true_class(positive, many=True), positive, strict=True):
        pred = Predictions(np.column_stack([1 - p.astype(np.float64), p]), kind="proba", index=binary.index)
        assert binary.kernel.error_of_true_class(one) == pytest.approx(binary.scorer(pred), rel=1e-12)
