"""A registered system (an ``ExternalSystemModel`` subclass) runs as a method of the v0.2 run path."""

from __future__ import annotations

import gc
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel
from tabarena.method import FitContext, MethodEntry, method_entry, register_method
from tabarena.pipeline import DEFAULT_PIPELINE, SYSTEM_PIPELINE
from tabarena.run import Seeds, read_arrays, run_item
from tabarena.run.machine import ENV_MEMORY, METHOD_MEMORY
from tabarena.run.row_ids import RowIds
from tabarena.systems import get_system_registry
from tabarena.systems._method import (
    DEFAULT_FIT_METRIC,
    RegisteredSystem,
    fit_scorer,
    handed_folds,
    handed_roles,
    system_method,
)
from tests.tabarena.pipeline.toy import toy_train
from tests.tabarena.run.helpers import toy_env, toy_frame, toy_item, toy_task

FIT_ARGUMENTS = (
    "target_name",
    "problem_type",
    "num_cpus",
    "num_gpus",
    "memory_limit",
    "time_limit",
    "random_state",
)


def _linear(problem_type: str, strength: float):
    return Ridge(alpha=strength) if problem_type == "regression" else LogisticRegression(C=strength, max_iter=500)


class RecordedSystem(ExternalSystemModel):
    """A linear model behind the old system interface. It keeps what it was handed."""

    seen: ClassVar[dict] = {}
    warmup_modules: ClassVar[tuple[str, ...]] = ("json",)

    def __init__(self, *, strength: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.strength = strength

    def _fit_system(self, X, y, *, eval_metric, validation_metadata, **given):
        group = validation_metadata.group_on
        self._no_feature = [] if group is None else ([group] if isinstance(group, str) else list(group))
        seen = {name: given[name] for name in FIT_ARGUMENTS}
        seen.update(
            columns=list(X.columns), metric=eval_metric.name, group_on=group, time_on=validation_metadata.time_on
        )
        seen.update(strength=self.strength, labels=y.to_numpy().copy(), rows=X.index.to_numpy().copy())
        seen.update(fold_of=getattr(self, "fold_of", None), info=getattr(self, "task_info", None))
        seen.update(roles=None if getattr(self, "fit_roles", None) is None else self.fit_roles.copy())
        type(self).seen = seen
        self._model = _linear(given["problem_type"], self.strength).fit(
            X.drop(columns=self._no_feature, errors="ignore"), y
        )
        return self

    def _predict(self, X):
        return pd.Series(self._model.predict(X.drop(columns=self._no_feature, errors="ignore")), index=X.index)

    def _predict_proba(self, X):
        proba = self._model.predict_proba(X.drop(columns=self._no_feature, errors="ignore"))
        frame = pd.DataFrame(proba, index=X.index, columns=self._model.classes_)
        return frame[frame.columns[::-1]]  # another column order than the task's

    def pre_predict(self):
        type(self).seen["prepared"] = True

    def cleanup(self):
        type(self).seen["cleaned"] = True

    def get_metadata(self) -> dict:
        return {"api_version": "toy-1"}


class ScoringSystem(RecordedSystem):
    """A system that holds out every fourth row, scores it with the task scorer it was handed, and says so."""

    def _fit_system(self, X, y, **given):
        from data_foundry.task import Predictions

        held = X.index[::4]
        super()._fit_system(X.drop(index=held), y.drop(index=held), **given)
        pred = Predictions(self._model.predict(X.loc[held]), kind="value", index=held)
        type(self).seen.update(held=held.to_numpy(), pred=pred.values, error=self.task_scorer.on(held.to_numpy())(pred))
        self.fit_metric_used = "task"
        return self


@pytest.fixture(autouse=True)
def registered():
    RecordedSystem.seen = {}
    method = system_method(RecordedSystem, name="RecordedSystem")
    register_method(MethodEntry("RecordedSystem", method, ({"strength": 2.0}, {})), replace=True)
    return method


@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_a_registered_system_runs_as_an_item(tmp_path, problem):
    task = toy_task(tmp_path, problem=problem, n=600)
    item, env = toy_item(task, method="RecordedSystem"), toy_env(tmp_path)
    record = run_item(item, env=env, on_error="raise")
    assert record.status == "ok"
    seen, split = RecordedSystem.seen, task.split(0, 0)
    train, test = split.train(), split.test()

    # what the system was handed
    assert seen["columns"] == list(train.X.columns) == ["a", "b", "c"]
    # the rows come in a random order under ids (tabarena.run.row_ids), each with its own label
    ids = RowIds.draw(train.X.index, Seeds.derive(task.seed, 0, 0, 0).data)
    assert sorted(seen["rows"]) == list(range(len(train))) and np.array_equal(seen["rows"], ids.ids)
    assert np.array_equal(seen["labels"], train.y.loc[ids.names(seen["rows"])].to_numpy())
    assert seen["fold_of"] is None, "rows that are exchangeable: the system's own folds"
    assert seen["info"] == task.info and seen["roles"].index.equals(pd.Index(seen["rows"]))
    assert (seen["target_name"], seen["problem_type"], seen["strength"]) == ("y", problem, 2.0)
    assert seen["metric"] == fit_scorer(task.info).name
    assert seen["random_state"] == Seeds.derive(task.seed, 0, 0, 0).model
    assert 0 < seen["time_limit"] <= item.budget.fit_s
    assert seen["num_cpus"] >= 1
    assert seen["memory_limit"] > 0
    assert seen["group_on"] is None
    assert seen["time_on"] is None
    assert seen["prepared"]

    # what the run stored: the system's test predictions in the task's class order, and no validation
    model = _linear(problem, 2.0).fit(train.X, train.y)
    expected = model.predict(test.X) if problem == "regression" else model.predict_proba(test.X)
    arrays = read_arrays(env.item_dir(item.method, item.key))
    stored = arrays.pred_test
    assert stored.kind == ("value" if problem == "regression" else "proba")
    np.testing.assert_allclose(np.asarray(stored.values), expected[np.argsort(np.argsort(stored.index))], rtol=1e-5)
    assert arrays.validation is None
    assert record.scores.val_error is None
    assert np.isfinite(record.scores.test_error)
    assert record.pipeline == SYSTEM_PIPELINE.refs()
    assert record.method.fit_metric_used == seen["metric"]
    assert record.method.hyperparameters == {"strength": 2.0}
    assert record.method_reported == {"api_version": "toy-1"}


class FoldTakingSystem(RecordedSystem):
    uses_run_folds = True


@pytest.mark.parametrize("context", ["none", "all_rows"])
def test_a_system_gets_the_group_columns_where_a_row_may_read_its_group_and_the_run_folds_on_request(tmp_path, context):
    register_method(
        MethodEntry("FoldTakingSystem", system_method(FoldTakingSystem, name="FoldTakingSystem"), ({},)), replace=True
    )
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=240), "g": np.repeat(np.arange(60), 4), "y": np.tile([0, 1, 1, 0], 60)})
    task = toy_task(tmp_path, frame=frame, group="g", group_context=context)
    ids = RowIds.draw(task.split(0, 0).train().X.index, Seeds.derive(task.seed, 0, 0, 0).data)

    record = run_item(toy_item(task, method="RecordedSystem"), env=toy_env(tmp_path), on_error="raise")
    assert record.status == "ok"
    seen = RecordedSystem.seen
    assert seen["columns"] == (["a"] if context == "none" else ["a", "g"])
    assert seen["group_on"] == "g"
    assert handed_roles(task.info)["group_labels"] == task.info.column_roles.group_labels
    assert seen["fold_of"] is None, "a system makes its own folds unless it asks for the run's"
    np.testing.assert_array_equal(seen["roles"]["g"].to_numpy(), frame["g"].to_numpy()[ids.names(seen["rows"])])

    record = run_item(toy_item(task, method="FoldTakingSystem"), env=toy_env(tmp_path / "folds"), on_error="raise")
    assert record.status == "ok"
    fold_of = FoldTakingSystem.seen["fold_of"]
    assert fold_of is not None and set(fold_of.index) == set(FoldTakingSystem.seen["rows"])
    groups = frame["g"].to_numpy()[ids.names(fold_of.index)]
    assert fold_of.groupby(groups).nunique().max() == 1, "every group in one fold"
    assert len(set(fold_of)) > 1


def test_the_folds_a_system_gets_are_the_default_folds_of_a_model_config():
    from tabarena.pipeline import DefaultValidation

    assert handed_folds(toy_train(300), seed=3) is None, "rows that are exchangeable: the system's own folds"
    train = toy_train(900, time="numeric")
    fold = handed_folds(train, seed=3)
    np.testing.assert_array_equal(fold.to_numpy(), DefaultValidation()(train, seed=3).fold_of()[0])
    by_time = fold.to_numpy()[np.argsort(train.time.to_numpy(), kind="stable")]
    assert (np.diff(by_time) != 0).sum() == len(np.unique(by_time)) - 1, "blocks in time"
    grouped = toy_train(600, groups=30)
    fold = handed_folds(grouped, seed=3)
    assert fold.groupby(grouped.groups.to_numpy()).nunique().max() == 1


def test_the_system_is_cleaned_up_when_the_run_lets_go_of_it(tmp_path, registered):
    task = toy_task(tmp_path)
    train = task.split(0, 0).train()
    fitted = registered({}).fit(train, ctx=FitContext.local(Seeds.derive(task.seed, 0, 0, 0), time_limit=30.0))
    assert "cleaned" not in RecordedSystem.seen
    del fitted
    gc.collect()
    assert RecordedSystem.seen["cleaned"]


def test_a_system_is_told_the_share_of_the_memory_that_stays_below_the_guards(tmp_path, registered, monkeypatch):
    """AutoGluon takes the limit it is given as free: told the whole machine, it filled a 128 GB host."""
    monkeypatch.setenv(ENV_MEMORY, "128")
    task = toy_task(tmp_path)
    record = run_item(toy_item(task, method="RecordedSystem"), env=toy_env(tmp_path), on_error="raise")
    assert record.resources.memory_gb == 128.0
    assert RecordedSystem.seen["memory_limit"] == pytest.approx(128 * METHOD_MEMORY)
    assert FitContext.local(Seeds.derive(task.seed, 0, 0, 0)).memory_gb == pytest.approx(128 * METHOD_MEMORY)


def test_no_time_limit_outside_a_timed_run(tmp_path, registered):
    task = toy_task(tmp_path)
    registered({}).fit(task.split(0, 0).train(), ctx=FitContext.local(Seeds.derive(task.seed, 0, 0, 0)))
    assert RecordedSystem.seen["time_limit"] is None


def test_probability_columns_that_are_no_classes_are_refused(tmp_path, registered, monkeypatch):
    task = toy_task(tmp_path, problem="multiclass")
    split = task.split(0, 0)
    fitted = registered({}).fit(split.train(), ctx=FitContext.local(Seeds.derive(task.seed, 0, 0, 0)))
    proba = RecordedSystem._predict_proba
    monkeypatch.setattr(RecordedSystem, "_predict_proba", lambda self, X: proba(self, X).add_prefix("class_"))
    with pytest.raises(ValueError, match="are not classes of the task"):
        fitted.predict(split.test())


def test_the_scorer_has_the_name_of_the_task_metric_or_the_default_of_the_problem_type(tmp_path):
    named = toy_task(tmp_path / "named", problem="binary", metric="f1")
    assert fit_scorer(named.info).name == "f1"
    other = toy_task(tmp_path / "other", problem="regression", metric="rmsle")
    assert fit_scorer(other.info).name == fit_scorer(toy_task(tmp_path / "rmse", problem="regression").info).name
    assert DEFAULT_FIT_METRIC["regression"] == "rmse"


def test_a_system_may_score_with_the_task_scorer_it_is_handed(tmp_path):
    """The option is the task's own metric on any of the handed rows; the name alone gives another number here."""
    from data_foundry.task import Predictions

    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=240), "b": rng.normal(size=240)})
    frame["y"] = 20.0 + 3.0 * frame["a"] + frame["b"] + rng.normal(scale=0.3, size=240)
    task = toy_task(tmp_path, frame=frame, problem="regression", metric="rmsle")
    train = task.split(0, 0).train()
    assert fit_scorer(task.info).name == "root_mean_squared_error", "AutoGluon has no scorer by the metric's name"

    fitted = system_method(ScoringSystem)({}).fit(train, ctx=FitContext.local(Seeds.derive(task.seed, 0, 0, 0)))
    seen = ScoringSystem.seen
    held, pred = seen["held"], seen["pred"]
    assert np.array_equal(held, train.X.index.to_numpy()[::4])
    assert seen["error"] == train.scorer.on(held)(Predictions(pred, kind="value", index=pd.Index(held)))
    truth = train.y.loc[held].to_numpy()
    assert seen["error"] == pytest.approx(np.sqrt(np.mean((np.log1p(pred) - np.log1p(truth)) ** 2)))
    assert seen["error"] != pytest.approx(np.sqrt(np.mean((pred - truth) ** 2)), rel=0.5)
    assert fitted.report().fit_metric_used == "task"
    assert fitted.system.task_scorer is None, "the fitted system keeps no rows"


def test_a_system_that_leaves_the_task_scorer_reports_the_named_metric(tmp_path, registered):
    task = toy_task(tmp_path)
    assert RecordedSystem.task_scorer is None
    assert RecordedSystem.fit_metric_used is None
    fitted = registered({}).fit(task.split(0, 0).train(), ctx=FitContext.local(Seeds.derive(task.seed, 0, 0, 0)))
    assert fitted.report().fit_metric_used == fit_scorer(task.info).name == "roc_auc"
    assert fitted.system.task_scorer is None


def test_every_registered_system_is_a_method_by_the_name_of_its_generator():
    registry = get_system_registry()
    assert registry
    for info in registry.values():
        generator = info.config_generator
        entry = method_entry(generator.name)
        assert entry.kind == "system"
        assert issubclass(entry.cls, RegisteredSystem)
        assert entry.cls.system_cls is info.system_cls
        assert entry.config(0) == dict(generator.manual_configs[0])
        settings = entry.cls.settings
        assert (settings.name, settings.pipeline, settings.fit_metric) == (generator.name, SYSTEM_PIPELINE, None)
        assert settings.warmup_modules == tuple(info.system_cls.warmup_modules)
        assert settings.remote == ("closed-source-api" in info.method_metadata.tags)
    with pytest.raises(KeyError, match="No method"):
        method_entry("no-such-system")


def test_a_config_system_of_the_model_registry_runs_as_a_model_and_is_a_system_on_a_leaderboard():
    pytest.importorskip("autogluon.tabular")
    from tabarena.models import get_model_registry

    portfolios = {
        info.method_metadata.method for info in get_model_registry().values() if info.method_metadata.is_config_system
    }
    assert "LightGBM-Prep-FTE25" in portfolios
    for name in portfolios:
        entry = method_entry(name)
        assert (entry.kind, entry.config_system, entry.leaderboard_kind) == ("model", True, "system")
        assert entry.default_pipeline == DEFAULT_PIPELINE and entry.config(0) != entry.config(1)
    assert not method_entry("LightGBM").config_system


@pytest.mark.models
@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_the_autogluon_system_runs_as_an_item(tmp_path, problem):
    """The registered AutoGluon system with a small preset: a predictor of its own, fit inside the item's budget."""
    from tabarena.run import Budget
    from tabarena.systems.autogluon.system import AutoGluonSystemModel

    method = system_method(AutoGluonSystemModel, name="AutoGluon_medium")
    register_method(MethodEntry("AutoGluon_medium", method, ({"preset": "medium_quality"},)), replace=True)
    frame = toy_frame(900, problem=problem)
    frame["c"] = pd.Categorical(frame["c"].map({0.0: "red", 1.0: "green", 2.0: "blue", 3.0: "grey"}))
    task = toy_task(tmp_path, problem=problem, frame=frame)
    assert dict(task.info.feature_kinds)["c"] == "categorical"
    budget = Budget(fit_s=240.0, predict_s=240.0, setup_s=120.0)
    item, env = toy_item(task, method="AutoGluon_medium", budget=budget), toy_env(tmp_path)
    record = run_item(item, env=env, on_error="raise")
    assert record.status == "ok"
    stored = read_arrays(env.item_dir(item.method, item.key)).pred_test
    classes = task.info.classes
    assert np.asarray(stored.values).shape == ((300,) if classes is None else (300, len(classes)))
    assert np.isfinite(record.scores.test_error)
    assert record.method.fit_metric_used == fit_scorer(task.info).name
    # better than a constant prediction: 1 - AUC of 0.5, the log loss of three even classes, the labels' deviation
    constant = {"binary": lambda: 0.5, "multiclass": lambda: np.log(3), "regression": task.split(0, 0).train().y.std}
    assert record.scores.test_error < 0.8 * constant[problem]()
    # the record names the families the predictor trained, so a family whose fit AutoGluon skipped is seen;
    # the task has a categorical column, which the fit of XGBoost has to take
    reported = record.method_reported
    assert reported["preset"] == "medium_quality" and reported["n_models"] == sum(reported["models"].values())
    assert {"LightGBM", "XGBoost", "CatBoost", "WeightedEnsemble"} <= set(reported["models"]), reported


@pytest.mark.models
def test_the_autogluon_system_bags_on_the_folds_of_the_run_on_a_grouped_task(tmp_path, monkeypatch):
    from autogluon.tabular import TabularPredictor

    from tabarena.run import Budget
    from tabarena.systems.autogluon.system import FOLD_COLUMN, AutoGluonSystemModel

    given = {}
    fit = TabularPredictor.fit

    def noting(self, train_data, **kwargs):
        groups = self._learner.groups
        given.update(groups=groups, columns=list(train_data.columns), folds=train_data[groups].nunique())
        return fit(self, train_data, **kwargs)

    monkeypatch.setattr(TabularPredictor, "fit", noting)
    method = system_method(AutoGluonSystemModel, name="AutoGluon_medium")
    register_method(MethodEntry("AutoGluon_medium", method, ({"preset": "medium_quality"},)), replace=True)
    frame = toy_frame(900)
    frame["g"] = np.arange(len(frame)) % 90
    task = toy_task(tmp_path, frame=frame, group="g")
    budget = Budget(fit_s=240.0, predict_s=240.0, setup_s=120.0)
    record = run_item(toy_item(task, method="AutoGluon_medium", budget=budget), env=toy_env(tmp_path), on_error="raise")
    assert record.status == "ok" and np.isfinite(record.scores.test_error)
    assert given["groups"] == FOLD_COLUMN and "g" not in given["columns"] and given["folds"] == 8


def test_the_autogluon_system_reports_the_models_it_trained_by_family():
    from tabarena.systems.autogluon.system import trained_models

    names = ["LightGBM_BAG_L1", "LightGBMXT_BAG_L1", "XGBoost_r33_BAG_L1", "XGBoost_BAG_L1", "WeightedEnsemble_L2"]
    assert trained_models(names, "WeightedEnsemble_L2") == {
        "n_models": 5,
        "models": {"LightGBM": 1, "LightGBMXT": 1, "WeightedEnsemble": 1, "XGBoost": 2},
        "best_model": "WeightedEnsemble_L2",
    }
    assert trained_models([], None) == {"n_models": 0, "models": {}, "best_model": None}
