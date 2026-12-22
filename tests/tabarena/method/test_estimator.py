"""The estimator: a registered method on a frame, with the predictions a benchmark run gives on the same rows."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("autogluon.tabular")
pytest.importorskip("lightgbm")

from autogluon.tabular import TabularPredictor
from autogluon.tabular.models import LGBModel

from tabarena.method import MethodEntry, TabArenaEstimator, register_method
from tabarena.pipeline import DefaultValidation
from tabarena.run import Seeds, read_arrays, run_item
from tests.tabarena.run.helpers import register_toy, toy_env, toy_frame, toy_item, toy_task

N = 900


def _task(tmp_path, problem: str):
    """A task with groups and training weights, so the roles travel through both paths."""
    frame = toy_frame(N, problem=problem).assign(customer=np.arange(N) % 300, w=np.linspace(0.5, 1.5, N))
    return toy_task(tmp_path, frame=frame, problem=problem, group="customer", sample_weight="w")


def _estimator(task, method: str, problem: str) -> TabArenaEstimator:
    metric = task.info.metric.name
    return TabArenaEstimator(method, metric=metric, problem_type=problem, seed=Seeds.derive(task.seed, 0, 0, 0))


@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_the_estimator_predicts_what_run_item_predicts(tmp_path, problem):
    register_method(MethodEntry("ToyLightGBM", LGBModel, ({"num_boost_round": 25},)), replace=True)
    task = _task(tmp_path, problem)
    item, env = toy_item(task, method="ToyLightGBM"), toy_env(tmp_path)
    record = run_item(item, env=env, on_error="raise")
    arrays = read_arrays(env.item_dir("ToyLightGBM", item.key))
    split = task.split(0, 0)
    train, test = split.train(), split.test()

    est = _estimator(task, "ToyLightGBM", problem)
    fitted = est.fit(train.X, train.y, groups=train.groups, sample_weight=train.sample_weight, outer=task.info.outer)

    assert fitted is est
    assert est.frame_.info == task.info
    raw = est._predict(test.X, test.groups, None)
    assert np.array_equal(raw.values, arrays.pred_test.values)
    assert np.array_equal(est.fitted_.validation.oof[0].values, arrays.validation.oof[0].values)
    assert json.loads(json.dumps(est.post_.params, default=float)) == record.predictions.post_params
    assert est.fitted_.report().child_seeds == record.method.child_seeds

    predicted = est.predict(test.X, groups=test.groups)
    assert predicted.shape == (len(test),)
    if problem == "regression":
        assert est.classes_ is None
        assert np.array_equal(predicted, raw.values)
        with pytest.raises(AttributeError, match="classification"):
            est.predict_proba(test.X, groups=test.groups)
    else:
        proba = est.predict_proba(test.X, groups=test.groups)
        assert proba.shape == (len(test), len(task.info.classes))
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
        assert list(est.classes_) == list(task.info.classes)
        assert set(predicted) <= set(task.info.classes)
        if not est.post_.steps:  # nothing kept: the probabilities are the raw output, the label the most probable
            assert np.array_equal(proba, raw.values)
            assert np.array_equal(predicted, est.classes_[raw.values.argmax(axis=1)])


def test_a_system_runs_through_the_estimator_as_through_run_item(tmp_path):
    register_toy()
    task = _task(tmp_path, "binary")
    item, env = toy_item(task), toy_env(tmp_path)
    run_item(item, env=env, on_error="raise")
    arrays = read_arrays(env.item_dir("ToySystem", item.key))
    split = task.split(0, 0)
    train, test = split.train(), split.test()

    est = _estimator(task, "ToySystem", "binary")
    est.fit(train.X, train.y, groups=train.groups, sample_weight=train.sample_weight, outer=task.info.outer)

    assert np.array_equal(est._predict(test.X, test.groups, None).values, arrays.pred_test.values)
    with pytest.raises(TypeError, match="is a system"):
        est.to_autogluon(train.X, train.y)


def test_plain_frames_fit_with_defaults_and_the_roles_are_checked():
    register_method(MethodEntry("ToyLightGBM", LGBModel, ({"num_boost_round": 25},)), replace=True)
    frame = toy_frame(700, problem="multiclass")
    X, y = frame.drop(columns="y"), frame["y"]
    X.index = pd.Index(np.arange(700) * 7 + 3)  # the row labels of a caller are not read
    y.index = X.index

    est = TabArenaEstimator("ToyLightGBM").fit(X, y)

    assert est.frame_.info.metric.name == "log_loss"
    assert est.frame_.info.outer.n_repeats == 0
    assert list(est.classes_) == ["high", "low", "mid"]
    assert est.predict_proba(X.iloc[:5]).shape == (5, 3)
    assert (est.predict(X) == y.to_numpy()).mean() > 0.6
    assert est.get_params()["method"] == "ToyLightGBM"
    assert est.set_params(config=0) is est
    with pytest.raises(ValueError, match="no parameters"):
        est.set_params(folds=3)
    with pytest.raises(ValueError, match="fit was given no groups"):
        est.predict(X, groups=y)
    with pytest.raises(RuntimeError, match="not fitted"):
        TabArenaEstimator("ToyLightGBM").predict(X)
    with pytest.raises(ValueError, match="700 rows"):
        TabArenaEstimator("ToyLightGBM").fit(X, y, groups=pd.Series(np.arange(10)))
    with pytest.raises(ValueError, match="reserved for the y"):
        TabArenaEstimator("ToyLightGBM").fit(X.assign(__target__=1.0), y.rename(None))

    grouped = TabArenaEstimator("ToyLightGBM").fit(X, y, groups=pd.Series(np.arange(700) % 100, name="customer"))
    assert grouped.frame_.info.outer.kind == "grouped"
    assert "customer" not in grouped.frame_.info.features
    with pytest.raises(ValueError, match="pass groups= to predict"):
        grouped.predict(X)
    assert grouped.predict(X, groups=np.arange(700) % 100).shape == (700,)

    labels = (y == "high").astype(int)  # integer class labels read as numbers unless the type is stated
    assert TabArenaEstimator("ToyLightGBM").fit(X, labels).frame_.info.problem_type == "regression"
    binary = TabArenaEstimator("ToyLightGBM", problem_type="binary").fit(X, labels)
    assert (binary.frame_.info.metric.name, list(binary.classes_)) == ("roc_auc", [0, 1])


def test_the_autogluon_arguments_give_the_fold_models_of_the_estimator(tmp_path):
    register_method(MethodEntry("ToyLightGBM", LGBModel, ({"num_boost_round": 25},)), replace=True)
    task = _task(tmp_path, "binary")
    split = task.split(0, 0)
    train, test = split.train(), split.test()
    roles = dict(groups=train.groups, sample_weight=train.sample_weight, outer=task.info.outer)
    est = _estimator(task, "ToyLightGBM", "binary").fit(train.X, train.y, **roles)

    args = _estimator(task, "ToyLightGBM", "binary").to_autogluon(train.X, train.y, **roles)

    assert (args.repeats, args.classes) == (1, (0, 1))
    assert args.fit["num_bag_folds"] == 8
    assert len(args.fit["ag_args_ensemble"]["custom_splits"]) == 8
    assert len(args.fit["train_data"]) == len(train)
    predictor = TabularPredictor(**{**args.init, "path": str(tmp_path / "exported")}).fit(**args.fit)
    proba = predictor.predict_proba(args.prepare(test.X, groups=test.groups)).to_numpy()
    assert np.allclose(proba, est._predict(test.X, test.groups, None).values, atol=1e-6)


def test_a_time_gives_blocked_folds_and_is_a_feature(tmp_path):
    register_method(MethodEntry("ToyLightGBM", LGBModel, ({"num_boost_round": 25},)), replace=True)
    frame = toy_frame(N, problem="regression")
    X, y = frame.drop(columns="y"), frame["y"]
    day = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(N) // 3, unit="D"), name="day")

    est = TabArenaEstimator("ToyLightGBM").fit(X, y, time=day)

    assert est.frame_.info.outer.kind == "temporal"
    assert est.frame_.info.features == ["a", "b", "c", "day"]
    assert (est.fitted_.validation.kind, est.fitted_.report().n_children) == ("blocked", 8)
    assert est.predict(X.iloc[:4], time=day.iloc[:4]).shape == (4,)
    assert est.predict(X.assign(day=day.to_numpy()).iloc[:4]).shape == (4,)  # the time may arrive inside X
    forward = TabArenaEstimator("ToyLightGBM", study={"validation": DefaultValidation(temporal="forward")})
    with pytest.raises(ValueError, match="these rows have none"):
        forward.fit(X, y, time=day)


class _SequentialBelowAll(LGBModel):
    parallel_folds_min_rows = 10**9


def test_a_bag_below_the_rows_of_parallel_folds_fits_its_folds_one_after_the_other(tmp_path):
    task = _task(tmp_path, "binary")
    train = task.split(0, 0).train()
    roles = dict(groups=train.groups, sample_weight=train.sample_weight, outer=task.info.outer)
    strategies = {}
    for name, model_cls in (("ToyLightGBM", LGBModel), ("ToySequential", _SequentialBelowAll)):
        register_method(MethodEntry(name, model_cls, ({"num_boost_round": 25},)), replace=True)
        args = _estimator(task, name, "binary").to_autogluon(train.X, train.y, **roles)
        strategies[name] = args.fit["ag_args_ensemble"].get("fold_fitting_strategy")
    assert strategies == {"ToyLightGBM": None, "ToySequential": "sequential_local"}
