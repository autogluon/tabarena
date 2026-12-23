"""Simulated ensembles under the task's scorer: selected, post-processed and scored as a run is."""

from __future__ import annotations

import numpy as np
import pytest
from tests.tabarena.store.conftest import TUNED_DATASETS, tuned_run

from tabarena.simulation.ensemble import GreedyEnsembler
from tabarena.simulation.task_scored import (
    TaskScoredEnsembleScorer,
    selection_inputs,
    task_metric,
    task_predictions,
)
from tabarena.store import RecordSource, repository_of, sides_of

IN_GROUP = [f"ToyTuned_c{config}" for config in (0, 1, 3, 4, 5)]


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    hosted = tuned_run(tmp_path, monkeypatch)
    main = RecordSource(hosted.store(), "ToyTuned").in_group(0)
    repo, sides = repository_of([main]), sides_of([main])
    return main, repo, sides, TaskScoredEnsembleScorer(repo, sides, ensembler_kwargs={"ensemble_size": 40})


def test_an_ensemble_of_one_config_has_the_errors_of_its_record(simulated):
    """The scorer, calibration and the decision rule of a simulation are those of a run, on every kind of task."""
    main, _, _, scorer = simulated
    records = main.results().set_index(["dataset", "framework"])
    kept = 0
    for dataset in TUNED_DATASETS:
        for name in IN_GROUP:
            alone = scorer.evaluate_task(dataset, 0, [name])
            record = records.loc[(dataset, name)]
            assert alone["metric_error"] == record.metric_error, (dataset, name)
            assert alone["metric_error_raw"] == record.metric_error_raw, (dataset, name)
            assert alone["metric_error_val"] == record.metric_error_val, (dataset, name)
            assert (alone["post_of"], alone["ensemble_weights"].tolist()) == (name, [1.0])
            kept += sum(bool(entry.get("kept")) for entry in alone["post_report"].values())
    assert kept >= 1, "at least one config keeps its calibration, so the refit is exercised"


def test_an_ensemble_is_selected_on_validated_rows_with_the_task_scorer(simulated):
    main, repo, sides, scorer = simulated
    records = main.results().set_index(["dataset", "framework"])
    for dataset in TUNED_DATASETS:
        mixed = scorer.evaluate_task(dataset, 0, IN_GROUP)
        best_val = min(records.loc[(dataset, name)].metric_error_val for name in IN_GROUP)
        assert mixed["metric_error_val"] <= best_val + 1e-9, dataset
        weights = mixed["ensemble_weights"]
        assert weights.shape == (5,) and weights.sum() == pytest.approx(1.0)
        assert mixed["post_of"] == IN_GROUP[int(np.argmax(weights))]
        assert mixed["fit_s"] > 0
        assert mixed["ensemble_models_used"].tolist() == (weights > 0).tolist()
    mixed = scorer.evaluate_task("toy_binary", 0, IN_GROUP)
    assert (mixed["ensemble_weights"] > 0).sum() >= 2, "columns a and b carry signal the configs split up"
    assert mixed["metric_error"] <= records.loc[("toy_binary", "ToyTuned_c3")].metric_error

    side = sides["toy_f1", 0]
    train = side.reference.train_rows(side.val_rows)
    metric = task_metric(train.scorer, side.reference.spec.info, side.val_rows)
    proba = repo.predict_val_multi(dataset="toy_f1", fold=0, configs=["ToyTuned_c3"], enforce_binary_1d=True)[0]
    labels = repo.labels_val(dataset="toy_f1", fold=0)
    assert metric.needs_pred and metric.error(labels, (proba > 0.5).astype(int)) == pytest.approx(
        records.loc[("toy_f1", "ToyTuned_c3")].metric_error_val
    )
    with pytest.raises(ValueError, match="bound to 300 rows"):
        metric(labels[:10], proba[:10])
    assert task_predictions(proba, side.reference.spec.info, side.val_rows).values.shape == (300, 2)


def test_the_repository_runs_an_ensemble_under_the_task_scorer(simulated):
    _, repo, sides, scorer = simulated
    mixed = scorer.evaluate_task("toy_multi", 0, IN_GROUP)
    frame, weights = repo.evaluate_ensemble(
        "toy_multi",
        0,
        configs=IN_GROUP,
        ensemble_cls=TaskScoredEnsembleScorer,
        ensemble_kwargs={"sides": sides},
        ensemble_size=40,
    )
    assert frame.metric_error.iloc[0] == mixed["metric_error"]
    assert frame.metric_error_val.iloc[0] == mixed["metric_error_val"]
    assert weights.iloc[0].tolist() == mixed["ensemble_weights"].tolist()

    with pytest.raises(KeyError, match="no rows are known for split 1 of toy_multi"):
        scorer.evaluate_task("toy_multi", 1, IN_GROUP)
    with pytest.raises(ValueError, match="selected on validated rows only"):
        TaskScoredEnsembleScorer(repo, sides, optimize_on="test")


def test_the_ensembler_scores_candidates_with_the_kernels_as_the_task_scorer_does(simulated):
    _, repo, sides, _ = simulated
    for dataset in ("toy_binary", "toy_multi", "toy_reg"):
        side = sides[dataset, 0]
        info, train = side.reference.spec.info, side.reference.train_rows(side.val_rows)
        metric = task_metric(train.scorer, info, side.val_rows)
        assert metric.kernel is not None, dataset
        proba = repo.predict_val_multi(dataset=dataset, fold=0, configs=["ToyTuned_c3"], enforce_binary_1d=True)[0]
        labels = repo.labels_val(dataset=dataset, fold=0)
        expected = train.scorer.on(side.val_rows)(task_predictions(proba, info, side.val_rows))
        assert -metric(labels, proba) == pytest.approx(expected, rel=1e-12), dataset
        assert metric.calls == 1


def test_log_loss_is_selected_on_the_probability_of_the_true_class(simulated):
    """One column per model selects the ensemble that the probabilities of every class select."""
    _, repo, sides, _ = simulated
    side = sides["toy_multi", 0]
    info, train = side.reference.spec.info, side.reference.train_rows(side.val_rows)
    preds = repo.predict_val_multi(dataset="toy_multi", fold=0, configs=IN_GROUP, enforce_binary_1d=True)
    labels = repo.labels_val(dataset="toy_multi", fold=0)
    weights = []
    for linear in (True, False):
        metric, selected_on, problem_type = selection_inputs(
            task_metric(train.scorer, info, side.val_rows), preds, info.problem_type, linear=linear
        )
        assert (selected_on.shape, problem_type) == (
            ((len(IN_GROUP), len(side.val_rows)), "binary") if linear else (preds.shape, "multiclass")
        )
        ensembler = GreedyEnsembler(problem_type=problem_type, metric=metric, ensemble_size=40)
        weights.append(ensembler.fit(predictions=selected_on, labels=labels).model_weights().tolist())
        assert metric.calls > 0
    assert weights[0] == weights[1]
    binary = sides["toy_binary", 0]
    metric = task_metric(
        binary.reference.train_rows(binary.val_rows).scorer, binary.reference.spec.info, binary.val_rows
    )
    assert selection_inputs(metric, preds, "binary", linear=True)[0] is metric, "ROC AUC selects on the predictions"
