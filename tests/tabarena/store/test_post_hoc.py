"""Calibration and a decision rule applied to stored results when they are read, fitted once and kept."""

from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

from tabarena.pipeline import Pipeline, Temperature, Threshold, ref_of
from tabarena.run.plan import stored_study
from tabarena.store import ResultStore, layout, write_references
from tabarena.store.post_hoc import post_key
from tabarena.store.source import RecordSource, record_times

from .conftest import host
from .helpers import ARENA, RELEASE, register_toys, release, run

DATASETS = ("toy_f1", "toy_multi")
THRESHOLD = Threshold(min_rows=50)
POST = {"calibration": Temperature(min_rows=60), "decision": THRESHOLD}
"""What the read adds: the calibration of the toy's own pipeline stays, the threshold is new."""


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """ToyCalibrated (a temperature, no decision rule) on a task scored on labels and on one scored on
    probabilities, hosted; and the same items run with a threshold, by item.
    """
    register_toys()
    release(tmp_path, monkeypatch, label_metric=True)
    with_threshold = {}
    for dataset in DATASETS:
        for config in (0, 1):
            run(tmp_path, "ToyCalibrated", dataset, config=config, fold=1)  # a split where the threshold helps
            threshold = stored_study({"decision": THRESHOLD})
            _, record = run(tmp_path / "with", "ToyCalibrated", dataset, config=config, fold=1, study=threshold)
            with_threshold[(dataset, config)] = record
    write_references(RELEASE, tmp_path / "bucket", datasets=list(DATASETS))
    return tmp_path, with_threshold


def _store(tmp_path, cache: str = "cache") -> ResultStore:
    return ResultStore(tmp_path / "bucket", ARENA, cache=tmp_path / cache)


def _counted(monkeypatch) -> list[int]:
    """Count the fits of calibration and the decision rule."""
    calls, fit_post = [], Pipeline.fit_post

    def counted(self, *args, **kwargs):
        calls.append(1)
        return fit_post(self, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit_post", counted)
    return calls


def _by_item(source: RecordSource) -> dict:
    return {(record.item.dataset, record.item.config): record for record in source.records()}


def test_a_read_with_a_decision_rule_scores_as_a_run_with_it_and_a_second_read_fits_nothing(stored, monkeypatch):
    tmp_path, with_threshold = stored
    hosted = host(tmp_path, "ToyCalibrated")
    store = _store(tmp_path)
    calls = _counted(monkeypatch)
    read = _by_item(RecordSource(store, "ToyCalibrated", post=POST))
    assert len(calls) == 2, "the elements are fitted once per record of the task they can change"

    kept = 0
    for key, record in read.items():
        ran = with_threshold[key]
        assert record.pipeline["calibration"] == ran.pipeline["calibration"], "the record's own calibration stays"
        assert record.pipeline["decision"] == ref_of(THRESHOLD) == ran.pipeline["decision"]
        assert record.scores.test_error == pytest.approx(ran.scores.test_error, rel=1e-12)
        assert record.scores.val_error == pytest.approx(ran.scores.val_error, rel=1e-12)
        assert record.scores.test_error_raw == pytest.approx(ran.scores.test_error_raw, rel=1e-12)
        if key[0] == "toy_f1":
            assert record.predictions.post_report == ran.predictions.post_report
            kept += bool(record.predictions.post_report["decision"]["kept"])
    assert kept, "the threshold is kept on some record of the task scored on labels"

    kept_file = store.cache / hosted.ref.key(
        layout.post_hoc_file(post_key(POST), "toy_f1", read["toy_f1", 0].item.fit_key)
    )
    assert kept_file.is_file(), "the read keeps what it fitted in the store's cache"
    assert not any((tmp_path / "bucket").rglob(layout.POST_HOC)), "the store itself is not written"

    again = _by_item(RecordSource(store, "ToyCalibrated", post=POST))
    assert len(calls) == 2, "a second read fits nothing"
    assert {key: record.scores for key, record in again.items()} == {key: record.scores for key, record in read.items()}

    RecordSource(store, "ToyCalibrated", post={"decision": Threshold(min_rows=60)}).records()
    assert len(calls) == 4, "other elements are fitted again"
    plain = _by_item(RecordSource(store, "ToyCalibrated"))
    assert all(
        "decision" not in record.pipeline or record.pipeline["decision"] != ref_of(THRESHOLD)
        for record in plain.values()
    )


def test_the_seconds_of_the_fit_are_stored_and_are_on_the_clocks_of_the_record_that_is_read(stored, monkeypatch):
    tmp_path, _ = stored
    store, hosted = _store(tmp_path), host(tmp_path, "ToyCalibrated")
    plain = _by_item(RecordSource(store, "ToyCalibrated"))
    read = _by_item(RecordSource(store, "ToyCalibrated", post=POST))
    again = _by_item(RecordSource(store, "ToyCalibrated", post=POST))
    fit_key = plain["toy_f1", 0].item.fit_key
    file = store.cache / hosted.ref.key(layout.post_hoc_file(post_key(POST), "toy_f1", fit_key))
    frame = pd.read_parquet(file)
    seconds = dict(zip(frame.config, frame.fit_s, strict=True))
    assert all(value > 0 for value in seconds.values())
    for config in (0, 1):
        before, after = plain["toy_f1", config], read["toy_f1", config]
        assert after.timing.fit_s == pytest.approx(before.timing.fit_s + seconds[config])
        assert after.timing.parts["post"] == pytest.approx(before.timing.parts["post"] + seconds[config])
        assert record_times(after)["time_post_s"] == pytest.approx(after.timing.parts["post"]), "counted once"
        assert again["toy_f1", config].timing == after.timing, "a stored time does not change from read to read"
        multi = read["toy_multi", config]
        assert multi.timing == plain["toy_multi", config].timing, "nothing is fitted where nothing can change"

    frame.drop(columns="fit_s").to_parquet(file)  # a file written without the column
    calls = _counted(monkeypatch)
    old = _by_item(RecordSource(_store(tmp_path), "ToyCalibrated", post=POST))
    assert not calls, "the missing time is no reason to fit again"
    assert old["toy_f1", 0].timing == plain["toy_f1", 0].timing
    assert old["toy_f1", 0].scores == read["toy_f1", 0].scores


def test_a_pack_with_the_elements_stores_them_with_the_upload_and_a_read_fits_nothing(stored, monkeypatch):
    tmp_path, with_threshold = stored
    hosted = host(tmp_path, "ToyCalibrated", post=POST)
    name = next(file for file in hosted.manifest["files"] if file.startswith(layout.POST_HOC))
    assert name.startswith(f"{layout.POST_HOC}/{post_key(POST)}/"), "the file is listed in the manifest, so uploaded"
    assert post_key({"calibration": None, "decision": THRESHOLD}) == post_key({"decision": THRESHOLD})

    calls = _counted(monkeypatch)
    read = _by_item(RecordSource(_store(tmp_path, "empty-cache"), "ToyCalibrated", post=POST))
    assert not calls, "the read takes the scores the pack stored"
    for key, record in read.items():
        assert record.scores.test_error == pytest.approx(with_threshold[key].scores.test_error, rel=1e-12)

    upload = tmp_path / "bucket" / hosted.ref.prefix  # an upload of an old pack, without the file
    shutil.rmtree(upload / layout.POST_HOC)
    manifest = json.loads((upload / "manifest.json").read_text())
    manifest["files"] = {file: held for file, held in manifest["files"].items() if not file.startswith(layout.POST_HOC)}
    (upload / "manifest.json").write_text(json.dumps(manifest))
    read_old = _by_item(RecordSource(_store(tmp_path, "other-cache"), "ToyCalibrated", post=POST))
    assert calls, "an upload without the file is read by fitting the elements"
    assert {key: record.scores for key, record in read_old.items()} == {
        key: record.scores for key, record in read.items()
    }


def test_the_pack_command_names_the_elements_by_place_at_their_newest_version():
    from tabarena.store.cli import _post_hoc

    stated = _post_hoc(["calibration=temperature", "decision=threshold"])
    assert stated == {"calibration": Temperature(), "decision": Threshold()}
    assert post_key(stated) == post_key({"decision": Threshold(), "calibration": Temperature()})
    for wrong in ("validation=holdout", "decision="):
        with pytest.raises(SystemExit, match="--post-hoc takes"):
            _post_hoc([wrong])
