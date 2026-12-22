"""Calibration, the decision rule, the pooled validation prediction and the check of a method's report."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tabarena.method import Validation
from tabarena.pipeline import (
    DEFAULT_PIPELINE,
    SYSTEM_PIPELINE,
    Auto,
    DefaultValidation,
    FoldModels,
    Holdout,
    KFold,
    Pipeline,
    Refit,
    StratifiedSubsample,
    Temperature,
    Threshold,
    check_validation,
    pooled_oof,
    reads_order_only,
    threshold_can_change,
)
from tabarena.pipeline.elements.calibration import ORDER_ONLY_BINARY
from tabarena.pipeline.post import may_be_tried

from .toy import Predictions, toy_train


def _report(train, splits, values, kind="proba", layers=None):
    """A method's report for inner splits, with ``values`` as its validation predictions per train row."""
    fold_of = splits.fold_of()
    oof = []
    for r in range(len(fold_of)):
        rows = np.flatnonzero(fold_of[r] >= 0)
        layer = values if layers is None else layers[r]
        oof.append(Predictions(layer[rows], kind, train.y.index[rows]))
    return Validation(tuple(oof), fold_of, splits.kind, dropped=splits.dropped)


def _probabilities(train, sharpness, seed=0):
    """Probabilities that lean to the true class, then sharpened: ``sharpness`` above 1 makes them overconfident."""
    rng = np.random.default_rng(seed)
    classes = list(train.info.classes)
    truth = train.y.map(classes.index).to_numpy()
    logits = rng.normal(size=(len(truth), len(classes)))
    logits[np.arange(len(truth)), truth] += 1.0
    logits *= sharpness
    logits -= logits.max(axis=1, keepdims=True)
    return (np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)).astype(np.float32)


def test_temperature_is_kept_for_overconfident_probabilities_and_left_out_for_calibrated_ones():
    train = toy_train(2000, problem="multiclass")
    splits = DefaultValidation()(train, seed=1)
    over = _report(train, splits, _probabilities(train, sharpness=4.0))
    post = DEFAULT_PIPELINE.fit_post(over, train, seed=3)
    entry = post.report["calibration"]
    assert entry["triggered"] and entry["kept"] and entry["error_after"] < entry["error_before"]
    assert 3.0 < post.params["calibration"] < 5.0  # the sharpening is undone
    raw = pooled_oof(over)
    assert train.scorer(post.transform(raw)) < train.scorer(raw)
    assert np.allclose(post.transform(raw).values.sum(axis=1), 1.0, atol=1e-5)
    assert post.report["decision"] == {
        "triggered": False,
        "kept": False,
        "rows": 2000,
        "why": post.report["decision"]["why"],
    }

    fine = _report(train, splits, _probabilities(train, sharpness=1.0))
    post = DEFAULT_PIPELINE.fit_post(fine, train, seed=3)
    assert post.report["calibration"]["triggered"] and not post.report["calibration"]["kept"]
    assert post.params == {} and post.transform(pooled_oof(fine)) is pooled_oof(fine)


def test_temperature_is_not_tried_where_the_metric_reads_the_order_alone():
    """One temperature keeps the order of a binary task's probabilities, so ROC AUC cannot change, on rows or on
    groups, and neither can a top-k share or a Gini.
    """
    train = toy_train(2000, metric="roc_auc")
    splits = DefaultValidation()(train, seed=1)
    over = _report(train, splits, _probabilities(train, sharpness=4.0))
    post = DEFAULT_PIPELINE.fit_post(over, train, seed=3)
    entry = post.report["calibration"]
    assert not entry["triggered"] and not entry["kept"] and "error_before" not in entry
    assert post.params == {} and post.transform(pooled_oof(over)) is pooled_oof(over)

    pred, scorer = pooled_oof(over), train.scorer
    assert scorer.rank_only and not Temperature().triggered(train.info, pred, scorer)
    per_group = SimpleNamespace(rank_only=False)  # the same metric on a task scored per group
    assert not Temperature().triggered(train.info, pred, per_group), "the trigger reads the metric, not the scorer"
    for name in ORDER_ONLY_BINARY:  # an order-only metric Data Foundry does not flag as rank-only
        info = SimpleNamespace(problem_type="binary", metric=SimpleNamespace(name=name, prediction="proba"))
        assert reads_order_only(info) and not Temperature().triggered(info, pred, per_group)
    for other in (toy_train(2000), toy_train(2000, problem="multiclass")):  # log loss reads the probabilities
        assert not other.scorer.rank_only
        assert Temperature().triggered(other.info, pooled_oof(over), other.scorer)


def test_a_threshold_is_tried_on_binary_tasks_scored_on_labels_alone():
    """The tasks a decision rule can change, and the tasks a read of stored results fits a calibration or a decision
    rule on.
    """
    f1, log_loss, roc_auc = (toy_train(200, metric=metric).info for metric in ("f1", "log_loss", "roc_auc"))
    multiclass, regression = toy_train(200, problem="multiclass").info, toy_train(200, problem="regression").info
    assert threshold_can_change(f1)
    assert not any(threshold_can_change(info) for info in (log_loss, roc_auc, multiclass, regression))
    assert may_be_tried(Threshold(), f1) and not may_be_tried(Threshold(), log_loss)
    assert may_be_tried(Temperature(), log_loss) and may_be_tried(Temperature(), multiclass)
    assert not any(may_be_tried(Temperature(), info) for info in (f1, roc_auc, regression))


def test_temperature_handles_zero_probabilities():
    train = toy_train(1200)
    values = np.where(_probabilities(train, 1.0) > 0.5, 1.0, 0.0).astype(np.float32)  # hard 0 and 1
    report = _report(train, DefaultValidation()(train, seed=1), values)
    post = Pipeline(decision=None).fit_post(report, train)
    out = post.transform(pooled_oof(report))
    assert np.isfinite(out.values).all() and post.report["calibration"]["kept"]
    assert train.scorer(out) < train.scorer(pooled_oof(report))


def test_threshold_is_tuned_for_a_label_metric_and_falls_back_to_the_most_probable_class():
    train = toy_train(3000, metric="f1")
    rng = np.random.default_rng(0)
    positive = (train.y == train.info.classes[1]).to_numpy()
    p1 = np.clip(np.where(positive, 0.32, 0.12) + rng.normal(0, 0.08, len(positive)), 0.01, 0.99)  # never above 0.5
    values = np.column_stack([1 - p1, p1]).astype(np.float32)
    report = _report(train, DefaultValidation()(train, seed=1), values)
    post = DEFAULT_PIPELINE.fit_post(report, train, seed=1)
    assert not post.report["calibration"]["triggered"]  # f1 takes labels
    entry = post.report["decision"]
    assert entry["kept"] and entry["error_after"] < entry["error_before"]
    assert 0.1 < post.params["decision"]["threshold"] < 0.4
    final = post.transform(pooled_oof(report))
    assert final.kind == "label" and set(final.values) <= set(train.info.classes)

    # without a kept rule a label metric still gets labels: the most probable class
    few = toy_train(300, metric="f1")
    report = _report(few, DefaultValidation()(few, seed=1), _probabilities(few, 1.0))
    post = DEFAULT_PIPELINE.fit_post(report, few)
    assert not post.report["decision"]["triggered"] and "500" in post.report["decision"]["why"]
    final = post.transform(pooled_oof(report))
    assert final.kind == "label"
    assert (final.values == np.asarray(few.info.classes)[pooled_oof(report).values.argmax(axis=1)]).all()


def test_threshold_ties_go_to_the_value_nearest_one_half():
    train = toy_train(600, metric="accuracy")
    positive = (train.y == train.info.classes[1]).to_numpy()
    values = np.column_stack([np.where(positive, 0.2, 0.8), np.where(positive, 0.8, 0.2)]).astype(np.float32)
    pred = Predictions(values, "proba", train.y.index)
    state = Threshold().fit(pred, train.scorer, train.info)
    assert state["threshold"] == pytest.approx(0.5)  # every threshold between 0.2 and 0.8 is perfect
    multi = toy_train(600, problem="multiclass", metric="accuracy")
    pred = Predictions(_probabilities(multi, 1.0), "proba", multi.y.index)
    assert Threshold().fit(pred, multi.scorer, multi.info)["threshold"] is None


def test_post_processing_is_skipped_without_validation_for_regression_and_for_systems():
    train = toy_train(1000, problem="regression")
    splits = DefaultValidation()(train, seed=1)
    report = _report(train, splits, np.zeros(1000, dtype=np.float32), kind="value")
    post = DEFAULT_PIPELINE.fit_post(report, train)
    assert not post.report["calibration"]["triggered"] and not post.report["decision"]["triggered"]
    pred = pooled_oof(report)
    assert post.transform(pred) is pred
    none = DEFAULT_PIPELINE.fit_post(None, train)
    assert none.report["calibration"]["why"] == "the method reported no validation" and none.transform(pred) is pred
    assert SYSTEM_PIPELINE.fit_post(report, train).report == {}


def test_holdout_validation_is_checked_on_seeded_parts_with_groups_whole():
    train = toy_train(4000, groups=80)
    splits = Holdout(0.5)(train, seed=1)
    report = _report(train, splits, _probabilities(train, sharpness=4.0))
    first = Pipeline().fit_post(report, train, seed=5)
    again = Pipeline().fit_post(report, train, seed=5)
    assert first.report == again.report and first.report["calibration"]["kept"]
    assert first.report["calibration"]["rows"] == len(pooled_oof(report).index) < 4000


def test_pooled_oof_is_the_row_mean_over_the_layers_that_hold_a_row():
    train = toy_train(600, problem="multiclass")
    splits = KFold(4, repeats=2)(train, seed=1)
    layers = [_probabilities(train, 1.0, seed=r) for r in range(splits.repeats)]
    report = _report(train, splits, None, layers=layers)
    pooled = pooled_oof(report)
    assert pooled.index.equals(train.y.index) and pooled.values.dtype == np.float32
    assert np.allclose(pooled.values, np.mean(layers, axis=0), atol=1e-6)
    partial = dataclasses.replace(
        report, oof=(report.oof[0], Predictions(report.oof[1].values[:100], "proba", report.oof[1].index[:100]))
    )
    pooled = pooled_oof(partial)
    assert np.allclose(pooled.values[150], layers[0][150]) and np.allclose(
        pooled.values[50], (layers[0][50] + layers[1][50]) / 2
    )
    own = dataclasses.replace(report, pooled=report.oof[0])
    assert pooled_oof(own) is report.oof[0]


def test_check_validation_accepts_the_default_folds_and_names_what_is_wrong():
    train = toy_train(900, problem="multiclass", groups=45, rare=(1,))
    splits = DefaultValidation()(train, seed=1)
    good = _report(train, splits, _probabilities(train, 1.0))
    check_validation(good, train)
    check_validation(None, train)
    layer = good.oof[0]

    def broken(**changes):
        return dataclasses.replace(good, **changes)

    cases = {
        "fold_of has shape": broken(fold_of=good.fold_of[:, :-1]),
        "dropped row": broken(fold_of=np.where(good.fold_of < 0, 0, good.fold_of)),
        "names a row twice": broken(oof=(dataclasses.replace(layer, index=layer.index[:-1].append(layer.index[:1])),)),
        "disagree": broken(oof=(Predictions(layer.values[:-1], "proba", layer.index[:-1]),)),
        "classes": broken(oof=(dataclasses.replace(layer, values=layer.values[:, :2]),)),
        "not finite": broken(oof=(dataclasses.replace(layer, values=np.where(layer.values > 2, 0, np.nan)),)),
    }
    for message, report in cases.items():
        with pytest.raises(ValueError, match=message):
            check_validation(report, train)
    # a model that validated rows of a group it also fitted
    leaky = good.fold_of.copy()
    rows = np.flatnonzero(train.groups.to_numpy() == train.groups.iloc[5])
    leaky[0, rows[0]] = (leaky[0, rows[0]] + 1) % splits.n_folds
    with pytest.raises(ValueError, match="group or unit that it also fitted"):
        check_validation(broken(fold_of=leaky), train)
    # the same report passes once the method states fit sides that leave the group out
    mask = np.stack([(leaky[0] != m) & (leaky[0] >= 0) for m in range(splits.n_folds)])
    mask[:, rows] = False
    check_validation(broken(fold_of=leaky, fit_mask=mask), train)


def test_final_model_rules():
    train = toy_train(900, time="numeric")
    kfold = DefaultValidation()(toy_train(900), seed=1)
    forward = DefaultValidation(temporal="forward")(train, seed=1)
    assert not Auto().refit(kfold, declared=False) and Auto().refit(kfold, declared=True)
    assert Auto().refit(forward, declared=False)  # the newest rows are in no fit side
    assert not Auto().refit(None, declared=True)  # one fit on all rows already
    assert not FoldModels().refit(forward, declared=True)
    assert Refit().refit(kfold, declared=False) and not Refit().refit(None, declared=False)
    assert Refit({"n_estimators": 10}) == Refit({"n_estimators": 10}) and hash(Refit({"a": 1})) == hash(Refit({"a": 1}))


def test_pipeline_replace_params_and_references():
    pipe = DEFAULT_PIPELINE.replace(final=Refit({"lr": 0.1}), calibration=None)
    assert Pipeline.from_refs(pipe.refs()) == pipe and set(pipe.refs()) == set(DEFAULT_PIPELINE.refs())
    assert len(pipe.refs()) == 7 and pipe.refs()["calibration"].id == "none"
    as_json = {name: dataclasses.asdict(ref) for name, ref in pipe.refs().items()}
    assert Pipeline.from_refs(json.loads(json.dumps(as_json))) == pipe  # a record stores JSON
    tuned = DEFAULT_PIPELINE.with_params({"validation.folds": 5, "features.text.n_components": 8, "decision": None})
    assert tuned.validation.folds == 5 and tuned.features["text"].n_components == 8 and tuned.decision is None
    assert DEFAULT_PIPELINE.validation.folds == 8  # the default is untouched
    swapped = DEFAULT_PIPELINE.with_params({"calibration": as_json["decision"], "sampler": StratifiedSubsample(50)})
    assert swapped.calibration == Threshold() and swapped.sampler.max_rows == 50
    assert DEFAULT_PIPELINE.with_params({"calibration.min_rows": 100}).calibration == Temperature(min_rows=100)
    assert SYSTEM_PIPELINE.features.steps == () and SYSTEM_PIPELINE.calibration is None
    with pytest.raises(TypeError):
        DEFAULT_PIPELINE.replace(nothing=1)
