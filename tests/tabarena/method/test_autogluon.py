"""The AutoGluon adapter: what each route hands to a fit, and what it reports back."""

from __future__ import annotations

import dataclasses
import json
import os
import pickle
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("autogluon.tabular")
pytest.importorskip("lightgbm")

from autogluon.tabular.models import LGBModel
from data_foundry.task import Predictions, Task

from tabarena.method import FitContext, MethodEntry, MethodSettings, register_method, settings_of
from tabarena.method.autogluon import (
    AutoGluonMethod,
    autogluon_scorer,
    reads_group_key,
    run_class,
    takes_stop_rows,
)
from tabarena.metrics.task_scorer import FastScorer
from tabarena.pipeline import (
    GAP_DROPPED,
    GROUP_KEY,
    NO_FEATURES,
    TINY,
    DefaultValidation,
    FeatureSteps,
    GroupKey,
    Holdout,
    NoValidation,
    Refit,
    check_validation,
    hold_to_range,
    ref_of,
)
from tabarena.pipeline.elements.features import group_key_codes
from tabarena.run import Seeds, read_arrays, run_item
from tabarena.run.machine import ENV_CPUS, ENV_GPUS
from tabarena.utils.ray_utils import DISABLE_RAY_WARMUP_ENV
from tests.tabarena.method.helpers import (
    GroupKeySpy,
    LimitedSpyModel,
    RefitsInItsBag,
    SpyModel,
    TargetMean,
    fit_method,
    logs,
)
from tests.tabarena.run.helpers import shipped_as_log, toy_env, toy_frame, toy_item, toy_task


def _rows(train, positions) -> list[int]:
    return train.X.index[np.asarray(positions)].tolist()


# ------------------------------------------------------------------------------------------------- the bag
def test_a_bag_fits_each_fold_on_its_rows_with_its_seed(tmp_path):
    task = toy_task(tmp_path, n=900)
    hp = {"log": str(tmp_path / "log")}
    split, train, seeds, method, fitted = fit_method(SpyModel, task, hp, seed_per_child=True)
    splits = method.settings.pipeline.validation(train, seed=seeds.data)
    fits, report = logs(tmp_path / "log"), fitted.report()

    assert (splits.n_folds, splits.repeats, len(fits)) == (8, 1, 8)
    for k, (fit, fold) in enumerate(zip(fits, splits.folds, strict=True)):
        assert fit["rows"] == _rows(train, fold.fit)
        assert fit["val_rows"] == _rows(train, fold.validate)
        assert fit["seed"] == seeds.model + k
    assert report.child_seeds == [seeds.model + k for k in range(8)]
    assert (report.n_children, report.repeats_done, report.refit) == (8, 1, False)
    assert report.child_fit_rows == [len(fold.fit) for fold in splits.folds]

    validation = fitted.validation
    check_validation(validation, train)
    assert validation.kind == "kfold"
    assert validation.fit_mask is None
    assert np.array_equal(validation.fold_of, splits.fold_of())
    assert validation.oof[0].values.shape == (len(train), 2)

    raw = fitted.predict(split.test())
    assert raw.kind == "proba"
    assert len(report.children_test) == 8
    mean = np.mean([child.values for child in report.children_test], axis=0)
    assert np.allclose(raw.values, mean, atol=1e-6)


def test_one_seed_for_every_fold_unless_the_model_states_a_seed_per_child(tmp_path):
    task = toy_task(tmp_path, n=900)
    _, _, seeds, method, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")})
    assert method.settings.seed_per_child is None  # the spy states nothing: AutoGluon's default
    assert {fit["seed"] for fit in logs(tmp_path / "log")} == {seeds.model}
    assert fitted.report().child_seeds == [seeds.model] * 8


def test_repeats_are_separate_bags_and_continue_the_seeds(tmp_path):
    task = toy_task(tmp_path, n=600)  # 400 train rows: 5 folds, 5 repeats
    hp = {"log": str(tmp_path / "log")}
    _, train, seeds, method, fitted = fit_method(SpyModel, task, hp, seed_per_child=True)
    splits = method.settings.pipeline.validation(train, seed=seeds.data)
    fits = logs(tmp_path / "log")

    assert (splits.n_folds, splits.repeats, len(fits)) == (5, 5, 25)
    assert [fit["seed"] for fit in fits] == [seeds.model + k for k in range(25)]
    assert [fit["val_rows"] for fit in fits] == [_rows(train, fold.validate) for fold in splits.folds]
    assert len(fitted.validation.oof) == 5
    assert np.array_equal(fitted.validation.fold_of, splits.fold_of())
    check_validation(fitted.validation, train)


def test_a_bag_out_of_time_keeps_the_repeats_it_finished(tmp_path):
    task = toy_task(tmp_path, n=600)
    log = tmp_path / "log"

    def left() -> float:  # plenty until two repeats are fitted, then less than one fit needs
        return 10_000.0 if len(list(log.glob("*.json"))) < 10 else 5.0

    _, train, _, _, fitted = fit_method(SpyModel, task, {"log": str(log), "needs_s": 50.0}, left=left)
    report = fitted.report()

    assert (report.repeats_done, report.n_children, len(logs(log))) == (2, 10, 10)
    assert len(fitted.validation.oof) == 2
    assert fitted.validation.fold_of.shape == (2, len(train))
    check_validation(fitted.validation, train)
    assert len(report.child_seeds) == 10


def test_no_time_for_the_first_repeat_is_a_time_limit_failure(tmp_path):
    task = toy_task(tmp_path, n=600)
    with pytest.raises(Exception) as caught:
        fit_method(SpyModel, task, {"log": str(tmp_path / "log"), "needs_s": 50.0}, time_limit=5.0)
    assert "TimeLimitExceeded" in {cls.__name__ for cls in type(caught.value).__mro__}


# ----------------------------------------------------------------------- holdout, no validation, the refit
def test_a_holdout_fits_one_model_and_reports_the_held_rows(tmp_path):
    task = toy_task(tmp_path, n=900)
    study = {"validation": Holdout(fraction=0.25)}
    split, train, seeds, method, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")}, study=study)
    (fold,) = method.settings.pipeline.validation(train, seed=seeds.data).folds
    (fit,) = logs(tmp_path / "log")

    assert fit["rows"] == _rows(train, fold.fit)
    assert fit["val_rows"] == _rows(train, fold.validate)
    assert fit["seed"] == seeds.model
    validation = fitted.validation
    check_validation(validation, train)
    assert validation.kind == "holdout"
    assert validation.oof[0].index.tolist() == _rows(train, fold.validate)
    assert fitted.report().children_test == ()
    assert fitted.predict(split.test()).values.shape == (300, 2)


def test_a_holdout_with_a_refit_predicts_with_a_model_on_all_rows(tmp_path):
    task = toy_task(tmp_path, n=900)
    study = {"validation": Holdout(fraction=0.25), "final": Refit()}
    _, train, seeds, _, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")}, study=study)
    first, second = logs(tmp_path / "log")

    assert (len(first["rows"]), first["seed"]) == (450, seeds.model)
    # AutoGluon refits on the fit side followed by the held-out rows
    assert second["rows"] == first["rows"] + first["val_rows"]
    assert sorted(second["rows"]) == train.X.index.tolist()
    assert (second["val_rows"], second["seed"]) == (None, seeds.model)  # the spy keeps one seed
    assert fitted.report().refit
    assert fitted.validation.kind == "holdout"


def test_knn_is_fitted_again_on_all_rows_after_a_holdout_and_only_in_this_benchmark(tmp_path):
    from tabarena.models.knn.model import KNNNewModel

    task = toy_task(tmp_path, n=900)
    held = fit_method(KNNNewModel, task, study={"validation": Holdout(fraction=0.25)})[-1]
    assert held.validation.kind == "holdout" and held.report().refit
    assert held.report().child_fit_rows == [450]
    split, _, _, _, alone = fit_method(KNNNewModel, task, study={"validation": NoValidation()})
    assert alone.validation is None and alone.report().refit
    # the two final models hold the same 600 rows, so they predict the same
    test = split.test()
    assert np.allclose(held.predict(test).values, alone.predict(test).values, atol=1e-6)
    # the legacy arenas read the class, which states no refit
    assert "refit_folds" not in KNNNewModel._get_default_ag_args_ensemble()


def test_without_validation_one_model_is_fitted_on_all_rows_with_the_seed_of_the_final_fit(tmp_path):
    task = toy_task(tmp_path, n=900)
    study = {"validation": NoValidation()}
    split, train, seeds, _, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")}, study=study)
    (fit,) = logs(tmp_path / "log")

    assert fitted.validation is None
    assert fit["rows"] == train.X.index.tolist()
    assert fit["val_rows"] is None
    assert fit["seed"] == seeds.model
    assert fitted.report().refit
    assert fitted.predict(split.test()).values.shape == (300, 2)

    varied = tmp_path / "varied"
    fit_method(SpyModel, task, {"log": str(varied)}, study=study, seed_per_child=True)
    assert logs(varied)[0]["seed"] == seeds.refit


def test_the_refit_hyperparameters_of_a_config_reach_the_model_fitted_on_all_rows(tmp_path):
    """A config that sets a hyperparameter for the refit only (a context cache) gets it on the model that predicts test."""
    task = toy_task(tmp_path, n=900)
    config = {"mark": "folds", "ag.refit_hyperparameters": {"mark": "final"}}
    _, _, seeds, _, _ = fit_method(
        SpyModel, task, {**config, "log": str(tmp_path / "refit")}, study={"final": Refit()}, seed_per_child=True
    )
    fits = logs(tmp_path / "refit")
    assert [fit["mark"] for fit in fits] == ["folds"] * 8 + ["final"]
    assert fits[-1]["seed"] == seeds.refit, "the refit keeps its seed next to the config's own hyperparameters"

    fit_method(SpyModel, task, {**config, "log": str(tmp_path / "single")}, study={"validation": NoValidation()})
    (single,) = logs(tmp_path / "single")
    assert single["mark"] == "final", "a fit without validation is the model fitted on all rows"


def test_a_model_reads_the_predict_limit_of_its_item_in_its_fit(tmp_path):
    task = toy_task(tmp_path, n=900)
    study = {"validation": NoValidation()}
    fit_method(SpyModel, task, {"log": str(tmp_path / "limit")}, study=study, predict_s=14_400.0)
    fit_method(SpyModel, task, {"log": str(tmp_path / "none")}, study=study)
    assert logs(tmp_path / "limit")[0]["predict_limit_s"] == 14_400.0
    assert logs(tmp_path / "none")[0]["predict_limit_s"] is None


def test_the_refit_has_a_seed_of_its_own_only_when_the_children_vary_theirs(tmp_path):
    """A method with one seed keeps it for the model that predicts test, so its folds validated that randomness."""
    task = toy_task(tmp_path, n=900)
    study = {"final": Refit()}
    _, _, seeds, _, _ = fit_method(SpyModel, task, {"log": str(tmp_path / "one")}, study=study)
    assert {fit["seed"] for fit in logs(tmp_path / "one")} == {seeds.model}

    _, _, seeds, _, fitted = fit_method(
        SpyModel, task, {"log": str(tmp_path / "own")}, study=study, seed_per_child=True
    )
    fits = logs(tmp_path / "own")
    assert [fit["seed"] for fit in fits[:8]] == [seeds.model + k for k in range(8)]
    assert fits[-1]["seed"] == seeds.refit
    assert seeds.refit not in fitted.report().child_seeds


def test_a_fit_without_validation_reports_the_rounds_it_trained(tmp_path):
    task = toy_task(tmp_path, n=900)
    study = {"validation": NoValidation()}
    _, _, _, _, fitted = fit_method(LGBModel, task, {"num_boost_round": 17}, study=study)
    assert fitted.report().trained["num_boost_round"] == 17


def test_folds_with_stop_rows_of_their_own_need_an_autogluon_that_takes_them(tmp_path):
    task = toy_task(tmp_path, n=900)
    study = {"validation": DefaultValidation(stop_fraction=0.2)}
    hp = {"log": str(tmp_path / "log")}
    if not takes_stop_rows():
        with pytest.raises(NotImplementedError, match="third array per split"):
            fit_method(SpyModel, task, hp, study=study)
        return
    _, train, seeds, method, fitted = fit_method(SpyModel, task, hp, study=study)
    splits = method.settings.pipeline.validation(train, seed=seeds.data)
    fits = logs(tmp_path / "log")

    assert len(fits) == len(splits.folds) == 8
    for fit, fold in zip(fits, splits.folds, strict=True):
        assert sorted(fit["rows"]) == _rows(train, fold.fit), "a child is fitted without its stop rows"
        assert fit["val_rows"] == _rows(train, fold.stop), "and stops on them"
    validation = fitted.validation
    check_validation(validation, train)
    assert sorted(validation.oof[0].index) == sorted(train.y.index), "every row is validated by a child"
    assert np.array_equal(validation.fold_of, splits.fold_of())
    assert [mask.sum() for mask in validation.fit_mask] == [len(fold.fit) for fold in splits.folds]
    assert fitted.report().child_fit_rows == [len(fold.fit) for fold in splits.folds]


def test_a_fit_reports_the_rules_that_changed_its_folds(tmp_path):
    rows = np.arange(900)
    frame = toy_frame(900, problem="regression").assign(when=rows.astype(float))
    task = Task.from_frame(
        frame,
        target="y",
        metric="rmse",
        splits=[(rows[:420], rows[720:])],  # 420 times of train rows, then the gap of 300
        name="toy_long_gap",
        path=tmp_path / "task",
        problem_type="regression",
        time="when",
        gap=300,
        gap_unit="steps",
    )
    # The default keeps no gap; the folds of the ablation that keeps it drop this one, which is as long as the rows.
    study = {"validation": DefaultValidation(gap=True)}
    _, train, seeds, method, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")}, study=study)

    splits = method.settings.pipeline.validation(train, seed=seeds.data)
    assert splits.kind == "blocked" and splits.rules == (TINY, GAP_DROPPED)
    assert fitted.report().size_rules_fired == [TINY, GAP_DROPPED]
    check_validation(fitted.validation, train)
    plain = fit_method(SpyModel, toy_task(tmp_path / "plain", n=900), {"log": str(tmp_path / "log")})[-1]
    assert plain.report().size_rules_fired == []


def test_a_fit_reports_the_most_memory_one_of_its_models_estimated(tmp_path):
    task = toy_task(tmp_path, n=900)
    *_, bag = fit_method(LGBModel, task, {"num_boost_round": 20})
    estimate = bag.report().memory_estimate_gb
    assert estimate is not None and 0 < estimate < 1
    assert bag.report().gpu_memory_estimate_gb is None

    *_, alone = fit_method(LGBModel, task, {"num_boost_round": 20}, study={"validation": NoValidation()})
    assert alone.report().memory_estimate_gb >= estimate  # one model on all rows, no less than a fold's

    *_, held = fit_method(LGBModel, task, {"num_boost_round": 20}, study={"validation": Holdout(fraction=0.25)})
    held.prepare_predict()  # the adapter loads a holdout model for the prediction, and reads the estimate then
    assert 0 < held.report().memory_estimate_gb <= alone.report().memory_estimate_gb


def test_a_refit_predicts_test_with_one_model_on_all_rows(tmp_path):
    task = toy_task(tmp_path, n=900, problem="regression")
    study = {"final": Refit()}
    split, train, seeds, _, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")}, study=study)
    fits, report = logs(tmp_path / "log"), fitted.report()

    assert len(fits) == 9
    assert fits[-1]["rows"] == train.X.index.tolist()
    assert fits[-1]["val_rows"] is None
    assert fits[-1]["seed"] == seeds.model
    assert report.refit
    assert report.refit_s > 0
    assert len(fitted.validation.oof) == 1  # the fold models still validate
    raw = fitted.predict(split.test())
    assert raw.kind == "value"
    assert raw.values.shape == (300,)
    assert report.children_test == ()


def test_a_class_that_refits_inside_its_bag_keeps_its_fold_models(tmp_path):
    """AutoGluon's refit inside a bag drops the fold models; the adapter runs the refit itself, after them."""
    task = toy_task(tmp_path, n=900)
    _, train, seeds, method, fitted = fit_method(RefitsInItsBag, task, {"log": str(tmp_path / "log")})
    fits, report = logs(tmp_path / "log"), fitted.report()

    assert method.settings.refit_folds
    assert len(fits) == 9
    assert fits[-1]["rows"] == train.X.index.tolist()
    assert fits[-1]["seed"] == seeds.model
    assert (len(report.child_fit_rows), len(report.child_val_errors), report.refit) == (8, 8, True)
    assert len(fitted.validation.oof) == 1


def test_a_class_states_its_refit_once():
    """``refit_folds`` says a refit predicts test, and with it that the class can be fitted on all rows."""
    assert MethodSettings(refit_folds=True).can_refit_full
    assert MethodSettings().replace(refit_folds=True).can_refit_full
    assert not MethodSettings().can_refit_full
    assert not MethodSettings(can_refit_full=True).refit_folds


def test_a_model_that_cannot_refit_refuses_a_refit(tmp_path):
    task = toy_task(tmp_path, n=900)
    with pytest.raises(ValueError, match="cannot be fitted again on all rows"):
        fit_method(SpyModel, task, {"log": str(tmp_path / "log")}, study={"final": Refit()}, can_refit_full=False)


def test_a_config_may_not_name_the_seed():
    with pytest.raises(ValueError, match="seed parameter 'seed'"):
        AutoGluonMethod(SpyModel, {"seed": 3})


# ------------------------------------------------------------------------------------------------ weights
def _weighted_task(tmp_path):
    frame = toy_frame(900)
    frame["w"] = np.where(np.arange(len(frame)) % 2 == 0, 3.0, 0.5)
    return toy_task(tmp_path, frame=frame, sample_weight="w")


def test_weights_reach_a_fit_that_takes_them(tmp_path):
    task = _weighted_task(tmp_path)
    _, train, _, _, _ = fit_method(SpyModel, task, {"log": str(tmp_path / "log")}, uses_sample_weight=True)
    assert "w" not in train.X.columns
    scale = train.sample_weight.mean()  # AutoGluon scales the weights to a mean of 1 over the rows it is given
    for fit in logs(tmp_path / "log"):
        assert np.allclose(fit["weights"], train.sample_weight.loc[fit["rows"]] / scale)
        assert "w" not in fit["columns"]


def test_a_fit_without_weights_gets_rows_redrawn_by_weight(tmp_path):
    task = _weighted_task(tmp_path)
    _, train, seeds, method, _ = fit_method(SpyModel, task, {"log": str(tmp_path / "a")})
    fit_method(SpyModel, task, {"log": str(tmp_path / "b")})
    splits = method.settings.pipeline.validation(train, seed=seeds.data)
    first, again = logs(tmp_path / "a"), logs(tmp_path / "b")

    for fit, fold in zip(first, splits.folds, strict=True):
        side = _rows(train, fold.fit)
        assert fit["weights"] is None
        assert len(fit["rows"]) == len(side)
        assert set(fit["rows"]) < set(side)
        assert len(set(fit["rows"])) < len(fit["rows"])
        heavy = np.mean(np.asarray(fit["rows"]) % 2 == 0)
        assert heavy > 0.75  # weight 3.0 against 0.5: six in seven draws
        assert fit["val_rows"] == _rows(train, fold.validate)  # the validation side is never redrawn
    assert [fit["rows"] for fit in first] == [fit["rows"] for fit in again]
    assert first[0]["rows"] != first[1]["rows"][: len(first[0]["rows"])]


# ------------------------------------------------------------------------------------------------- limits
def test_the_limit_is_held_against_the_largest_single_fit(tmp_path):
    task = toy_task(tmp_path, n=900)  # 600 train rows; a fold fits 525
    assert AutoGluonMethod(LimitedSpyModel, {}).settings.max_rows == 550
    _, _, _, _, fitted = fit_method(LimitedSpyModel, task, {"log": str(tmp_path / "log")})
    assert fitted.report().n_children == 8
    with pytest.raises(ValueError, match=r"max_rows: 600 > 550"):
        fit_method(LimitedSpyModel, task, {"log": str(tmp_path / "log2")}, study={"final": Refit()})
    with pytest.raises(ValueError, match=r"max_rows: 600 > 550"):
        fit_method(LimitedSpyModel, task, {"log": str(tmp_path / "log3")}, study={"validation": NoValidation()})


def test_no_fit_is_skipped_on_its_gpu_memory_estimate(tmp_path):
    fit_method(SpyModel, toy_task(tmp_path, n=900), {"log": str(tmp_path / "log")}, study={"final": Refit()})
    fits = logs(tmp_path / "log")
    assert fits
    assert {fit["gpu_ratio"] for fit in fits} == {None}


# ------------------------------------------------------------------------------------------- the task scorer
@pytest.mark.parametrize(
    ("problem", "metric"), [("binary", "roc_auc"), ("multiclass", "log_loss"), ("regression", "rmse")]
)
def test_a_fit_scores_its_validation_rows_with_the_task_metric(tmp_path, problem, metric):
    task = toy_task(tmp_path, n=900, problem=problem, metric=metric)
    _, _, _, _, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")})
    fits, report = logs(tmp_path / "log"), fitted.report()
    assert report.fit_metric_used == "task"
    # the score a fit computed in its loop (labels as a bare array) is the task error of its validation rows
    assert np.allclose([-fit["val_score"] for fit in fits], report.child_val_errors, atol=1e-6)
    assert all(np.isfinite(report.child_val_errors))


def test_a_label_metric_scores_labels_inside_the_fit(tmp_path):
    task = toy_task(tmp_path, n=900, metric="f1")
    _, _, _, _, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")})
    fits, report = logs(tmp_path / "log"), fitted.report()
    assert np.allclose([-fit["val_score"] for fit in fits], report.child_val_errors, atol=1e-6)
    assert all(0 <= error < 0.5 for error in report.child_val_errors)


def test_lightgbm_stops_on_the_task_scorer(tmp_path):
    task = toy_task(tmp_path, n=900)
    _, _, _, _, fitted = fit_method(LGBModel, task, {"num_boost_round": 40})
    predictor, name = fitted._models[0]
    bag = predictor._trainer.load_model(name)
    child = bag.load_child(bag.models[0])
    assert type(child).__name__ == "LGBModel"
    assert child.stopping_metric.name == "task_roc_auc"
    assert child.params_trained["num_boost_round"] <= 40
    assert all(0 < error < 0.3 for error in fitted.report().child_val_errors)


def test_a_library_metric_or_none_replaces_the_task_scorer(tmp_path):
    task = toy_task(tmp_path, n=900)
    _, _, _, _, fitted = fit_method(LGBModel, task, {"num_boost_round": 20}, fit_metric="log_loss")
    predictor, name = fitted._models[0]
    assert predictor.eval_metric.name == "log_loss"
    assert fitted.report().fit_metric_used == "log_loss"
    assert all(0 < error < 0.3 for error in fitted.report().child_val_errors)  # reported in the task metric


def test_autogluons_own_validation_score_is_the_task_error_of_the_layer(tmp_path):
    task = toy_task(tmp_path, n=900, problem="multiclass")
    _, train, _, _, fitted = fit_method(LGBModel, task, {"num_boost_round": 20})
    predictor, name = fitted._models[0]
    layer = fitted.validation.oof[0]
    error = train.scorer.on(np.asarray(layer.index))(layer)
    assert np.isclose(-predictor._trainer.get_model_attribute(name, "val_score"), error, atol=1e-6)


def test_inside_a_fit_the_task_metric_is_computed_with_the_kernels(tmp_path):
    task = toy_task(tmp_path, n=900, problem="multiclass")
    train = task.split(0, 0).train()
    scorer = autogluon_scorer(train.scorer, train.info, present=[0, 1, 2], folder=tmp_path)
    assert isinstance(scorer._scorer(), FastScorer)
    rows = train.X.index.to_numpy()
    labels = pd.Categorical(train.y, categories=train.info.classes).codes.astype(int)
    proba = np.random.default_rng(0).dirichlet(np.ones(3), size=len(rows)).astype(np.float32)
    expected = train.scorer(Predictions(proba, kind="proba", index=train.X.index))
    scorer.bind(rows)
    assert scorer(labels, proba) == pytest.approx(-expected, rel=1e-12)
    assert scorer(pd.Series(labels, index=rows), proba) == pytest.approx(-expected, rel=1e-12)
    assert isinstance(pickle.loads(pickle.dumps(scorer))._scorer(), FastScorer)


def test_the_scorer_refuses_labels_that_are_not_those_of_its_rows(tmp_path):
    task = toy_task(tmp_path, n=900)
    train = task.split(0, 0).train()
    scorer = autogluon_scorer(train.scorer, train.info, present=[0, 1], folder=tmp_path)
    rows = train.X.index[:50].to_numpy()
    labels = train.y.iloc[:50].to_numpy().astype(int)
    proba = np.linspace(0.1, 0.9, 50)

    with pytest.raises(ValueError, match="carry no row positions while bound to no rows"):
        scorer(labels, proba)
    scorer.bind(rows)
    assert -1 <= scorer(labels, proba) <= 0
    with pytest.raises(ValueError, match="bound to 50 rows"):
        scorer(labels[:40], proba[:40])
    scorer.bind(rows)  # a new fit: the labels of its first call are checked again
    with pytest.raises(ValueError, match="not those of the 50 validation rows"):
        scorer(labels[::-1].copy(), proba)
    with pytest.raises(ValueError, match="not those of the 50 validation rows"):
        scorer(pd.Series(labels, index=train.X.index[50:100]), proba)
    assert -1 <= scorer(pd.Series(labels, index=rows), proba) <= 0
    again = pickle.loads(pickle.dumps(scorer))
    assert again._rows is None  # a pickled scorer carries no rows
    assert again._table is None
    assert len(pickle.dumps(scorer)) < 2_000


# ------------------------------------------------------------------------------------- classes and rare rows
def test_a_dropped_rare_class_keeps_its_column(tmp_path):
    frame = toy_frame(900, problem="multiclass")
    frame.loc[1, "y"] = "rare"  # one row, on the train side of split (0, 0)
    task = toy_task(tmp_path, frame=frame, problem="multiclass")
    split, train, _, _, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")})
    classes = list(task.info.classes)
    rare = classes.index("rare")

    assert fitted.validation.dropped.tolist() == [train.X.index.get_loc(1)]
    assert all(1 not in fit["rows"] and 1 not in fit["val_rows"] for fit in logs(tmp_path / "log"))
    assert fitted.report().classes_fitted == 3
    raw = fitted.predict(split.test())
    assert raw.values.shape == (300, 4)
    assert (raw.values[:, rare] == 0).all()
    assert np.allclose(raw.values.sum(axis=1), 1.0, atol=1e-5)
    assert (fitted.validation.oof[0].values[:, rare] == 0).all()
    check_validation(fitted.validation, train)


# ------------------------------------------------------------------------------------------------ fold steps
def test_a_fold_step_is_fitted_on_the_fit_side_of_each_fold(tmp_path):
    task = toy_task(tmp_path, n=900, problem="regression")
    study = {"features": FeatureSteps((("target_mean", TargetMean()),))}
    split, train, seeds, method, fitted = fit_method(SpyModel, task, {"log": str(tmp_path / "log")}, study=study)
    splits = method.settings.pipeline.validation(train, seed=seeds.data)
    for fit, fold in zip(logs(tmp_path / "log"), splits.folds, strict=True):
        assert fit["columns"] == ["a", "b", "c_mean", "c_fit_rows"]
        assert fit["first_row"]["c_fit_rows"] == len(fold.fit)  # fitted on the fit side, not on all rows
    raw = fitted.predict(split.test())
    assert np.isfinite(raw.values).all()


def test_lightgbm_hands_the_target_to_a_fold_step(tmp_path):
    task = toy_task(tmp_path, n=900, problem="regression")
    study = {"features": FeatureSteps((("target_mean", TargetMean()),))}
    split, _, _, _, fitted = fit_method(LGBModel, task, {"num_boost_round": 20}, study=study)
    predictor, name = fitted._models[0]
    bag = predictor._trainer.load_model(name)
    child = bag.load_child(bag.models[0])
    assert type(child._model_specific_feature_generators).__name__ == "StepGenerator"
    assert child._model_specific_feature_generators._state["n"] == 525
    assert np.isfinite(fitted.predict(split.test()).values).all()


# ------------------------------------------------------------------------------------------ the group key
KEYED = NO_FEATURES.plus("group_key", GroupKey())
"""A pipeline whose only feature step hands the group of each row."""


def _grouped_task(tmp_path, n: int = 900, problem: str = "binary"):
    """Rows in 39 named groups. A fold of the toy task takes every third row, so it takes whole groups."""
    frame = toy_frame(n, problem=problem)
    frame["g"] = [f"site {row % 39}" for row in range(n)]
    return toy_task(tmp_path, frame=frame, group="g", problem=problem)


def _fit_keyed(model_cls, task, tmp_path, **study):
    """Fit as a run does: the row steps of the pipeline on the train rows, then the method on what they made."""
    hp = {"log": str(tmp_path / "log")}
    split, seeds = task.split(0, 0), Seeds.derive(task.seed, 0, 0, 0)
    settings = settings_of(model_cls, hp, {"features": KEYED, **study}).replace(parallel_folds=False)
    method = AutoGluonMethod(model_cls, hp, settings=settings)
    steps, train = settings.pipeline.features.fit_transform(split.train())
    return split, train, steps, method.fit(train, ctx=FitContext.local(seeds, time_limit=600.0))


def _keys_seen(tmp_path) -> list[dict]:
    found = [json.loads(path.read_text()) for path in (tmp_path / "log" / "keys").glob("*.json")]
    return sorted(found, key=lambda seen: seen["at"])


@pytest.mark.parametrize("validation", [None, Holdout(fraction=0.25), NoValidation()], ids=["bag", "holdout", "none"])
def test_a_model_that_reads_group_keys_gets_the_group_of_each_row_at_fit_and_at_predict(tmp_path, validation):
    task = _grouped_task(tmp_path)
    study = {} if validation is None else {"validation": validation}
    split, train, steps, fitted = _fit_keyed(GroupKeySpy, task, tmp_path, **study)

    assert reads_group_key(GroupKeySpy) and not reads_group_key(SpyModel)
    assert list(train.X.columns) == ["a", "b", "c", GROUP_KEY], "the group column of the task is no feature"
    key_of = train.X[GROUP_KEY].to_dict()
    assert np.array_equal(train.X[GROUP_KEY], group_key_codes(train.groups))
    fits = [seen for seen in _keys_seen(tmp_path) if seen["fit"]]
    assert len(fits) == (8 if validation is None else 1)
    for seen in fits:  # every fit, of a fold too, reads the keys of its own rows
        assert seen["keys"] == [key_of[row] for row in seen["rows"]]
    assert all(fit["columns"] == ["a", "b", "c"] for fit in logs(tmp_path / "log")), "the spy fits without the key"

    test = steps.transform(split.test())
    raw = fitted.predict(test)
    assert raw.values.shape == (300, 2)
    for seen in _keys_seen(tmp_path)[-(8 if validation is None else 1) :]:  # each model that predicts the test rows
        assert not seen["fit"] and seen["rows"] == test.X.index.tolist()
        assert seen["keys"] == test.X[GROUP_KEY].tolist()
    # the outer split holds whole groups out: no test row names a group of the fit
    assert not set(test.X[GROUP_KEY]) & set(train.X[GROUP_KEY])
    assert np.array_equal(test.X[GROUP_KEY], group_key_codes(split.test().groups))


def test_a_pipeline_with_the_group_key_needs_a_model_that_reads_it(tmp_path):
    with pytest.raises(ValueError, match="does not read"):
        _fit_keyed(SpyModel, _grouped_task(tmp_path), tmp_path)
    # on a task without groups the step writes nothing, and any class fits as it does without the step
    plain = toy_task(tmp_path / "plain", n=900)
    split, train, steps, fitted = _fit_keyed(SpyModel, plain, tmp_path, validation=NoValidation())
    assert list(train.X.columns) == ["a", "b", "c"] and steps.steps == []
    _, _, _, _, without = fit_method(
        SpyModel, plain, {"log": str(tmp_path / "other")}, study={"validation": NoValidation()}
    )
    assert np.array_equal(fitted.predict(split.test()).values, without.predict(split.test()).values)


def test_the_group_key_keeps_its_type_behind_a_fold_step(tmp_path):
    """A fold step is a feature generator of the model, and the columns it passes on keep their special types."""
    from autogluon.common.features.types import S_GROUP_KEY

    steps = FeatureSteps((("target_mean", TargetMean()), ("group_key", GroupKey())))
    task = _grouped_task(tmp_path, problem="regression")
    _, train, _, fitted = _fit_keyed(GroupKeySpy, task, tmp_path, features=steps, validation=NoValidation())
    (fit,) = logs(tmp_path / "log")
    assert fit["columns"] == ["a", "b", "c_mean", "c_fit_rows"]
    (seen,) = [one for one in _keys_seen(tmp_path) if one["fit"]]
    key_of = train.X[GROUP_KEY].to_dict()
    assert seen["keys"] == [key_of[row] for row in seen["rows"]]
    predictor, name = fitted._models[0]
    model = predictor._trainer.load_model(name)
    assert model._feature_metadata.get_features(required_special_types=[S_GROUP_KEY]) == [GROUP_KEY]


def test_the_group_key_reaches_a_model_through_a_run(tmp_path):
    register_method(MethodEntry("ToyGroupKeySpy", GroupKeySpy, ({"log": str(tmp_path / "log")},)), replace=True)
    task, env = _grouped_task(tmp_path), toy_env(tmp_path)
    item = toy_item(task, method="ToyGroupKeySpy", study={"features": dataclasses.asdict(ref_of(KEYED))})
    record = run_item(item, env=env, on_error="raise")

    assert record.status == "ok" and record.data.n_features_model == 4
    seen = _keys_seen(tmp_path)
    train_keys = set(group_key_codes(task.split(0, 0).train().groups))
    test_keys = set(group_key_codes(task.split(0, 0).test().groups))
    fits = [one for one in seen if one["fit"]]
    assert len(fits) == 8 and all(set(one["keys"]) <= train_keys for one in fits)
    assert all(set(one["keys"]) == test_keys for one in seen[-8:])


# ------------------------------------------------------------------------------------------ the run class
def test_the_run_class_is_found_by_name_in_another_process():
    cls = run_class(LGBModel)
    assert cls is run_class(LGBModel)
    assert issubclass(cls, LGBModel)
    assert (cls.__name__, cls.ag_key) == ("LGBModel", LGBModel.ag_key)
    assert pickle.loads(pickle.dumps(cls)) is cls
    code = (
        "import pickle, sys; cls = pickle.loads(bytes.fromhex(sys.argv[1])); "
        "print(cls.__name__, cls.__mro__[2].__module__)"
    )
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, pickle.dumps(cls).hex()], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["LGBModel", LGBModel.__module__]


def test_folds_fitted_in_ray_workers_report_the_same_as_in_process(tmp_path):
    pytest.importorskip("ray")
    task = toy_task(tmp_path, n=900)
    _, _, _, _, local = fit_method(LGBModel, task, {"num_boost_round": 20})
    _, _, _, _, remote = fit_method(LGBModel, task, {"num_boost_round": 20}, parallel_folds=True)
    assert remote.report().parallel_folds
    assert np.allclose(remote.report().child_val_errors, local.report().child_val_errors, atol=1e-6)
    assert np.allclose(remote.validation.oof[0].values, local.validation.oof[0].values, atol=1e-6)


# ------------------------------------------------------------------------------------------- the warm-up
def test_only_a_bag_with_parallel_folds_has_ray_started_by_the_warmup(monkeypatch):
    monkeypatch.setenv(ENV_CPUS, "6")
    monkeypatch.setenv(ENV_GPUS, "0")
    settings = settings_of(LGBModel)
    assert AutoGluonMethod(LGBModel, settings=settings)._ray_resources() == (6, 0)
    assert AutoGluonMethod(LGBModel, settings=settings.replace(parallel_folds=False))._ray_resources() is None
    for validation in (Holdout(0.2), NoValidation()):
        one_fit = settings.replace(pipeline=settings.pipeline.replace(validation=validation))
        assert AutoGluonMethod(LGBModel, settings=one_fit)._ray_resources() is None
    monkeypatch.setenv(ENV_GPUS, "1")  # AutoGluon runs the folds of a GPU bag as Ray tasks too
    assert AutoGluonMethod(LGBModel, settings=settings.replace(gpus=1))._ray_resources() == (6, 1)
    assert AutoGluonMethod(LGBModel, settings=settings.replace(gpus=0))._ray_resources() == (6, 0)


def test_the_warmup_runs_what_the_class_declares(tmp_path, monkeypatch):
    """A model of TabArena's registry names its imports in ``warmup_modules`` and may state a ``warmup`` of its own."""
    (tmp_path / "declared_for_warmup.py").write_text("LOADED = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "declared_for_warmup", raising=False)
    calls = []

    class Declares(SpyModel):
        warmup_modules = ("declared_for_warmup",)

        @classmethod
        def warmup(cls, **context) -> None:
            calls.append(context)

    settings = settings_of(Declares).replace(parallel_folds=False, cheap_hyperparameters={"rounds": 1})
    AutoGluonMethod(Declares, settings=settings).warmup()

    assert "declared_for_warmup" in sys.modules
    assert [call["hyperparameters"] for call in calls] == [{"rounds": 1}]


def test_the_warmup_fits_once_on_made_up_rows_when_it_knows_the_problem_type(tmp_path):
    """The dummy fit of the registry: with the config and the cheap settings, once per problem type, no task rows."""

    class Fresh(SpyModel):  # a class of its own: the registry remembers which classes it has fitted in this process
        warmup_dummy_fit_kwargs: ClassVar[dict] = {"n_categorical": 0}  # the spy fits a linear model on numbers

    log = tmp_path / "fits"
    log.mkdir()
    settings = settings_of(Fresh).replace(parallel_folds=False, cheap_hyperparameters={"sleep": 0.0})
    method = AutoGluonMethod(Fresh, {"log": str(log), "sleep": 5.0}, settings=settings)

    def fits() -> list[dict]:
        return [json.loads(path.read_text()) for path in sorted(log.iterdir())]

    method.warmup()  # ``prepare`` warms for a whole batch and knows no task
    assert fits() == []
    np.random.seed(11)
    before = np.random.get_state()[1].copy()
    started = time.perf_counter()
    method.warmup("binary")
    assert time.perf_counter() - started < 5.0  # the cheap settings replaced the config's five seconds
    assert (np.random.get_state()[1] == before).all()
    (fit,) = fits()
    assert len(fit["rows"]) == 96 and fit["val_rows"] is None
    method.warmup("binary")
    assert len(fits()) == 1
    method.warmup("regression")
    assert len(fits()) == 2


def test_a_fit_after_the_dummy_fit_equals_a_fit_without_it(tmp_path):
    class Fresh(LGBModel):
        pass

    task = toy_task(tmp_path, n=900)
    _, _, _, method, cold = fit_method(Fresh, task, {"num_boost_round": 20})
    method.warmup("binary")
    _, _, _, _, warm = fit_method(Fresh, task, {"num_boost_round": 20})
    assert np.array_equal(warm.validation.oof[0].values, cold.validation.oof[0].values)


def test_the_warmup_starts_ray_with_the_cpus_of_the_fit():
    pytest.importorskip("ray")
    code = (
        "from autogluon.tabular.models import LGBModel; from tabarena.method.autogluon import AutoGluonMethod; "
        "AutoGluonMethod(LGBModel).warmup(); import ray; "
        "print(ray.is_initialized(), int(ray.cluster_resources()['CPU']))"
    )
    env = {name: value for name, value in os.environ.items() if name != DISABLE_RAY_WARMUP_ENV}  # set by the suite
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-P", "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**env, ENV_CPUS: "2", ENV_GPUS: "0"},
    )
    assert out.stdout.split()[-2:] == ["True", "2"]


# --------------------------------------------------------------------------------------------- through a run
@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_run_item_with_lightgbm(tmp_path, problem):
    register_method(MethodEntry("ToyLightGBM", LGBModel, ({"num_boost_round": 25},)), replace=True)
    task = toy_task(tmp_path, n=900, problem=problem)
    env = toy_env(tmp_path)
    record = run_item(toy_item(task, method="ToyLightGBM"), env=env, on_error="raise")

    assert record.status == "ok"
    assert record.method.child_seeds == [record.seeds.model + k for k in range(8)]
    assert record.scores.test_error > 0
    assert record.scores.val_error > 0
    arrays = read_arrays(env.item_dir("ToyLightGBM", toy_item(task, method="ToyLightGBM").key))
    assert len(arrays.children) == 8
    mean = np.mean([child.values for child in arrays.children], axis=0)
    assert np.allclose(arrays.pred_test.values, mean, atol=1e-6)
    assert arrays.validation.fold_of.shape == (1, 600)
    assert isinstance(arrays.fit_rows, pd.Index)


class _WildSpy(SpyModel):
    """A spy whose prediction for the first row of every call is far outside the targets."""

    ag_key = "WILDSPY"
    ag_name = "WildSpy"

    def _predict_proba(self, X, **kwargs):
        out = np.asarray(super()._predict_proba(X, **kwargs), dtype=np.float64).copy()
        out[0] = 1e6
        return out


def test_a_wild_validation_prediction_is_scored_inside_the_fit_as_the_run_stores_it(tmp_path):
    frame = toy_frame(300, problem="regression")
    task = toy_task(tmp_path, frame=frame, problem="regression", metric=shipped_as_log("rmse"))
    # the fit scores each child's validation rows with the task scorer: unheld, the exponential of 1e6 fails it
    _, train, _, _, fitted = fit_method(_WildSpy, task, {"log": str(tmp_path / "log")})
    assert max(float(np.max(layer.values)) for layer in fitted.validation.oof) == 1e6
    held = hold_to_range(fitted, train)
    check_validation(held.validation, train)
    assert held.bounds_report["validation"] > 0
    assert all(np.isfinite(error) for error in held.report().child_val_errors)


def test_a_model_fit_is_told_its_memory_when_the_item_has_less_than_its_host(monkeypatch):
    """AutoGluon reads the free memory of the host by itself, which is not the item's inside a SLURM job."""
    import psutil

    from tabarena.method.autogluon import _Work
    from tabarena.run.machine import GB, METHOD_MEMORY

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=64 * GB, available=60 * GB))

    def args(memory_gb: float) -> dict:
        ctx = SimpleNamespace(budget_s=float("inf"), cpus=2, gpus=0, memory_gb=memory_gb)
        return _Work.fit_args(SimpleNamespace(ctx=ctx, settings=SimpleNamespace(gpus=0)))

    assert "memory_limit" not in args(64 * METHOD_MEMORY), "the whole host: AutoGluon reads its free memory"
    assert "memory_limit" not in args(63 * METHOD_MEMORY), "a job with nearly the whole node is the whole machine"
    assert args(60 * METHOD_MEMORY)["memory_limit"] == 60 * METHOD_MEMORY
    assert args(8 * METHOD_MEMORY)["memory_limit"] == 8 * METHOD_MEMORY


def test_the_warmup_states_the_memory_of_a_limited_item_before_ray_starts(monkeypatch):
    """The fold workers of Ray take their environment when Ray starts, which is in the warm-up and not in the fit."""
    import psutil

    from tabarena.method import autogluon
    from tabarena.run.machine import ENV_MEMORY, GB, METHOD_MEMORY

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=64 * GB, available=60 * GB))
    seen = {}
    started = lambda **resources: seen.update(limit=os.environ.get(autogluon.AG_MEMORY_LIMIT), **resources)
    monkeypatch.setattr("tabarena.utils.ray_utils.ensure_ray_initialized", started)
    method = AutoGluonMethod(SpyModel, settings=settings_of(SpyModel).replace(parallel_folds=True))
    monkeypatch.setattr(type(method), "_ray_resources", lambda self: (2, 0))

    monkeypatch.setenv(autogluon.AG_MEMORY_LIMIT, "")  # recorded, so the value the warm-up writes ends with the test
    monkeypatch.delenv(autogluon.AG_MEMORY_LIMIT)
    monkeypatch.setenv(ENV_MEMORY, "64")
    method.warmup()
    assert seen["limit"] is None and autogluon.AG_MEMORY_LIMIT not in os.environ, "a whole machine states no limit"
    monkeypatch.setenv(ENV_MEMORY, "8")
    method.warmup()
    assert float(seen["limit"]) == 8 * METHOD_MEMORY, "set when Ray starts, so its workers have it"
