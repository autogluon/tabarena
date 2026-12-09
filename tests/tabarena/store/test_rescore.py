"""Stored predictions are scored again without a refit."""

from __future__ import annotations

import dataclasses

import numpy as np
import pyarrow.parquet as pq
import pytest
from data_foundry.release import get_release

from tabarena.pipeline import ElementRef, Pipeline
from tabarena.store import NeedsRefitError, final_prediction, rescore, write_references, write_rescored
from tabarena.store.rescore import KEY_COLUMNS, SCORE_COLUMNS

from .conftest import host
from .helpers import RELEASE, run


@pytest.fixture
def calibrated(toys):
    for config in (0, 1):
        run(toys, "ToyCalibrated", "toy_multi", config=config)
    write_references(RELEASE, toys / "bucket", datasets=["toy_multi"])
    return host(toys, "ToyCalibrated")


def test_a_rescore_with_the_same_scorer_gives_the_scores_of_the_run(calibrated):
    store = calibrated.store()
    record = store.record(method="ToyCalibrated", config=0, dataset="toy_multi", repeat=0, fold=0)
    held, reference = store.arrays(record), store.reference(record)
    assert record.predictions.post_report["calibration"]["triggered"]
    train = reference.train_rows(held.fit_rows.to_numpy())

    scores = rescore(record, held, reference, train)
    assert scores == record.scores
    split = get_release(RELEASE).task("toy_multi").split(0, 0)
    assert rescore(record, held, split, split.train()) == record.scores, "the split of the container scores the same"

    final = final_prediction(record, held, reference.spec.info)
    assert reference.score(final).test_error == record.scores.test_error
    kept = record.predictions.post_report["calibration"]["kept"]
    assert (final.values.tobytes() != held.pred_test.values.tobytes()) == kept
    rows = store.rows(record, "test")
    assert np.array_equal(rows[["pred_final.0", "pred_final.1", "pred_final.2"]].to_numpy(), final.values)


def test_a_record_of_an_earlier_version_of_a_feature_step_or_sampler_is_scored_again(calibrated):
    """Scoring again reads calibration and the decision rule, so the other elements need not be registered."""
    store = calibrated.store()
    record = store.record(method="ToyCalibrated", config=0, dataset="toy_multi", repeat=0, fold=0)
    held, reference = store.arrays(record), store.reference(record)
    gone = {
        "sampler": ElementRef("stratified_subsample", 0, {"max_rows": 10}),
        "features": ElementRef("no_such_steps", 1, {}),
    }
    earlier = record.model_copy(update={"pipeline": {**record.pipeline, **gone}})
    with pytest.raises(ValueError, match="No element 'stratified_subsample' at version 0 is registered"):
        Pipeline.from_refs(earlier.pipeline)

    assert rescore(earlier, held, reference, reference.train_rows(held.fit_rows.to_numpy())) == record.scores
    raw = dataclasses.replace(held, pred_final=None)
    final = final_prediction(earlier, raw, reference.spec.info)
    assert final.values.tobytes() == final_prediction(record, held, reference.spec.info).values.tobytes()
    # the two elements that are read still have to be registered
    unknown = {**record.pipeline, "calibration": ElementRef("no_such_calibrator", 1, {})}
    with pytest.raises(ValueError, match="No element 'no_such_calibrator'"):
        final_prediction(record.model_copy(update={"pipeline": unknown}), raw, reference.spec.info)


def test_a_changed_label_changes_the_rescore_and_nothing_stored(calibrated, tmp_path):
    store = calibrated.store()
    record = store.record(method="ToyCalibrated", config=1, dataset="toy_multi", repeat=0, fold=0)
    held, reference = store.arrays(record), store.reference(record)
    rows = reference.rows.copy()
    test_rows = reference.positions("test")
    rows.loc[test_rows[:40], "y"] = rows.loc[test_rows[:40], "y"].map({"low": "high", "mid": "low", "high": "mid"})
    changed = dataclasses.replace(reference, rows=rows)

    scores = rescore(record, held, changed, changed.train_rows(held.fit_rows.to_numpy()))
    assert scores.test_error > record.scores.test_error and scores.val_error == record.scores.val_error
    assert scores.test_labels_hash != record.scores.test_labels_hash

    write_rescored(tmp_path / "rescored.parquet", [(record, scores)])
    frame = pq.ParquetFile(tmp_path / "rescored.parquet").read().to_pandas()
    assert list(frame.columns) == [*KEY_COLUMNS, *SCORE_COLUMNS] and len(frame) == 1
    assert (frame.config[0], frame.test_error[0]) == (1, scores.test_error)
    assert store.record(method="ToyCalibrated", config=1, dataset="toy_multi", repeat=0, fold=0) == record


def test_a_fit_that_read_the_task_scorer_needs_a_refit(calibrated):
    store = calibrated.store()
    record = store.record(method="ToyCalibrated", config=0, dataset="toy_multi", repeat=0, fold=0)
    held, reference = store.arrays(record), store.reference(record)
    used = record.model_copy(update={"method": record.method.model_copy(update={"fit_metric_used": "task"})})
    with pytest.raises(NeedsRefitError, match="needs a refit"):
        rescore(used, held, reference, reference.train_rows(held.fit_rows.to_numpy()))


def test_a_rescore_under_a_metric_that_takes_labels_gives_the_scores_of_the_run(tuned):
    """The raw output of such a task is probabilities, and both the run and the rescore score them as labels."""
    store = tuned.store()
    record = store.record(method="ToyTuned", config=3, dataset="toy_f1", repeat=0, fold=0)
    held, reference = store.arrays(record), store.reference(record)
    assert (reference.spec.info.metric.prediction, held.pred_test.kind) == ("label", "proba")

    assert rescore(record, held, reference, reference.train_rows(held.fit_rows.to_numpy())) == record.scores
