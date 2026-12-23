"""Results are read for a release: the dataset build and the scorer of every record are held against it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from data_foundry.release import RELEASE_STORE_ENV, build_release, get_release
from data_foundry.schema import MetricSpec
from data_foundry.task import source_from_frame

from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2 import SplitSet
from tabarena.contexts.tabarena_v0pt2.evaluation import method_state
from tabarena.store import RecordSource, folder_bucket, for_release, rescore_upload, upload_rescored, write_references
from tabarena.store.cli import main
from tests.tabarena.run.helpers import toy_frame

from .conftest import host
from .helpers import ARENA, RELEASE, _source, register_toys, run

NEW = "Toy-v1@2026.12.2"
METHOD = "ToyCalibrated"
DATASETS = ("toy_cost", "toy_multi", "toy_reg")
FIRST = SplitSet("first", tasks=lambda spec: True, splits=lambda spec: [(0, 0)])
UNCHANGED_ROWS = SplitSet("unchanged", tasks=lambda spec: spec.name != "toy_reg", splits=lambda spec: [(0, 0)])


def _cost(matrix: list[list[float]], n: int = 240):
    """A binary toy task scored by a cost matrix, which the scorer reads and a fit does not."""
    rows = np.arange(n)
    splits = [(rows[rows % 3 != k], rows[rows % 3 == k]) for k in range(3)]
    metric = MetricSpec(
        name="cost_matrix",
        kind="custom",
        prediction="proba",
        greater_is_better=False,
        origin="context",
        params={"labels": [0, 1], "matrix": matrix, "prediction": "proba"},
    )
    frame = toy_frame(n)
    return source_from_frame(frame, name="toy_cost", target="y", metric=metric, splits=splits, problem_type="binary")


def _specs(release: str) -> dict:
    return {spec.name: spec for spec in get_release(release).tasks()}


def _planned() -> pd.DataFrame:
    rows = [{"dataset": dataset, "repeat": 0, "fold": 0, "config": config} for dataset in DATASETS for config in (0, 1)]
    return pd.DataFrame(rows)


@pytest.fixture
def two_releases(tmp_path, monkeypatch):
    """Two configs on three tasks under one release, hosted, and a second release next to it.

    The second release has another cost matrix for ``toy_cost`` (the scorer changes, the fit key does not),
    three more rows in ``toy_reg`` (another dataset build) and the same ``toy_multi``.
    """
    register_toys()
    folder = tmp_path / "released"
    multi = _source("toy_multi", "multiclass", "log_loss", 600)
    build_release(RELEASE, [_cost([[0, 1], [1, 0]]), multi, _source("toy_reg", "regression", "rmse", 180)], folder)
    build_release(NEW, [_cost([[0, 1], [5, 0]]), multi, _source("toy_reg", "regression", "rmse", 183)], folder)
    monkeypatch.setenv(RELEASE_STORE_ENV, str(folder))
    for dataset in DATASETS:
        for config in (0, 1):
            run(tmp_path, METHOD, dataset, config=config)
    write_references(RELEASE, tmp_path / "bucket")
    return host(tmp_path, METHOD)


def test_a_record_counts_for_a_release_by_its_build_and_its_scorer(two_releases):
    store, old, new = two_releases.store(), _specs(RELEASE), _specs(NEW)
    assert old["toy_cost"].fit_key == new["toy_cost"].fit_key
    assert old["toy_cost"].fingerprints.score != new["toy_cost"].fingerprints.score
    assert old["toy_reg"].fit_key != new["toy_reg"].fit_key and old["toy_multi"] == new["toy_multi"]

    records = store.records(METHOD, governs=True)
    same = for_release(store, METHOD, records, old)
    assert len(same.kept) == 6 and same.stale.empty and same.scores == {}
    held = for_release(store, METHOD, records, new)
    assert set(held.kept.dataset) == {"toy_multi"} and len(held.kept) == 2
    assert dict(zip(held.stale.dataset, held.stale.why, strict=True)) == {"toy_cost": "scorer", "toy_reg": "build"}
    without = {name: spec for name, spec in new.items() if name != "toy_multi"}
    assert set(for_release(store, METHOD, records, without).stale.query("dataset == 'toy_multi'").why) == {"dataset"}

    build = old["toy_reg"].fit_key
    by_build = store.record(method=METHOD, config=0, dataset="toy_reg", repeat=0, fold=0, fit_key=build)
    assert by_build.item.fit_key == build
    with pytest.raises(KeyError):
        store.record(method=METHOD, config=0, dataset="toy_reg", repeat=0, fold=0, fit_key=new["toy_reg"].fit_key)

    state = method_state(store, METHOD, _planned(), specs=new)
    assert (state.state, state.missing, state.stale) == ("incomplete", 4, 4)
    assert "4 have one of another dataset build or scorer" in state.why
    assert method_state(store, METHOD, _planned(), specs=old).state == "complete"
    assert method_state(store, METHOD, _planned()).state == "complete", "without a release every record counts"

    source = RecordSource(store, METHOD, specs=new, release=NEW)
    assert set(source.rows.dataset) == {"toy_multi"} and len(source.stale) == 4
    assert set(source.results().dataset) == {"toy_multi"} and set(source.attempts().dataset) == {"toy_multi"}
    with pytest.raises(ValueError, match="need its name"):
        RecordSource(store, METHOD, specs=new)

    assert TabArenaV0pt2Context(RELEASE, n_configs=2).state(store, METHOD, splits=FIRST).state == "complete"
    newer = TabArenaV0pt2Context(NEW, n_configs=2).state(store, METHOD, splits=FIRST)
    assert (newer.state, newer.missing, newer.stale) == ("incomplete", 2, 2), "toy_cost waits for a rescore"
    assert newer.lacks == ("toy_reg",), "the release of the upload holds another build, so it is no missing item"
    newer = TabArenaV0pt2Context(NEW, n_configs=2)
    assert set(newer.entries(store, METHOD, splits=FIRST).dataset) == {"toy_multi"}


def test_a_rescore_makes_an_upload_count_for_a_release_with_another_scorer(two_releases, tmp_path):
    store, root, new = two_releases.store(), two_releases.root, _specs(NEW)
    out = tmp_path / "rescored-out"
    with pytest.raises(FileNotFoundError):
        rescore_upload(store, METHOD, new, NEW, out)  # the store has no reference file of the new release
    write_references(NEW, root)

    done = rescore_upload(store, METHOD, new, NEW, out)
    assert (done.records, done.other_build, done.needs_refit) == (2, ("toy_reg",), ())
    cost = new["toy_cost"]
    upload = two_releases.ref.upload
    assert done.files == (
        f"rescored/{cost.fingerprints.score}/{ARENA}/{METHOD}/{upload}/toy_cost/{cost.fit_key}.parquet",
    )
    assert (out / done.files[0]).is_file()
    before = RecordSource(store, METHOD, specs=new, release=NEW)
    assert list(before.stale.why).count("scorer") == 2, "a rescore counts once the store holds its file"

    bucket = folder_bucket(root)
    assert upload_rescored(bucket, out / "rescored") == 1
    assert upload_rescored(bucket, out / "rescored") == 1, "a file the store holds with the same bytes is kept"

    stored = {r.item.config: r for r in RecordSource(store, METHOD, dataset="toy_cost").records()}
    source = RecordSource(two_releases.store(), METHOD, specs=new, release=NEW)
    assert set(source.rows.dataset) == {"toy_cost", "toy_multi"}
    assert dict(zip(source.stale.dataset, source.stale.why, strict=True)) == {"toy_reg": "build"}
    split = get_release(NEW).task("toy_cost").split(0, 0)
    rescored = [record for record in source.records() if record.item.dataset == "toy_cost"]
    assert len(rescored) == 2
    for record in rescored:
        was = stored[record.item.config].scores
        assert record.scores.score_fp == cost.fingerprints.score != was.score_fp
        raw = split.score(store.arrays(record).pred_test).test_error
        assert record.scores.test_error_raw == pytest.approx(raw), "the raw prediction under the new cost matrix"
        assert record.scores.test_error_raw > was.test_error_raw, "a missed positive costs five times as much"
        assert record.scores.test_labels_hash == was.test_labels_hash
        assert source.reference(record).spec.fingerprints.score == cost.fingerprints.score
        assert stored[record.item.config] == store.record(
            method=METHOD, config=record.item.config, dataset="toy_cost", repeat=0, fold=0
        ), "nothing stored changes"
    results = source.results().set_index(["dataset", "framework"]).metric_error
    for record in rescored:
        assert results[("toy_cost", f"{METHOD}_c{record.item.config}")] == record.scores.test_error
    attempts = source.attempts().set_index(["dataset", "config"]).test_error
    assert attempts[("toy_cost", 0)] == rescored[0].scores.test_error

    state = method_state(store, METHOD, _planned(), specs=new)
    assert (state.state, state.missing, state.stale) == ("incomplete", 2, 2), "toy_reg needs a rerun"
    context = TabArenaV0pt2Context(NEW, n_configs=2)
    assert context.state(store, METHOD, splits=UNCHANGED_ROWS).state == "complete"
    whole = context.state(store, METHOD, splits=FIRST)
    assert (whole.state, whole.partial, whole.lacks, whole.missing) == ("complete", True, ("toy_reg",), 0)
    entries = context.entries(store, METHOD, splits=UNCHANGED_ROWS)
    default = entries[(entries.dataset == "toy_cost") & (entries.variant == "default")]
    assert default.metric_error.iloc[0] == rescored[0].scores.test_error
    old_entries = TabArenaV0pt2Context(RELEASE, n_configs=2).entries(store, METHOD, splits=UNCHANGED_ROWS)
    old_default = old_entries[(old_entries.dataset == "toy_cost") & (old_entries.variant == "default")]
    assert old_default.metric_error.iloc[0] == stored[0].scores.test_error


def test_the_command_line_rescores_an_upload_for_a_new_release(two_releases, tmp_path, capsys):
    root, out, refs = str(two_releases.root), tmp_path / "out", tmp_path / "refs"
    where = ["--root", root, "--arena", ARENA, "--method", METHOD]
    assert main(["rescore", *where, "--release", NEW, "--out", str(out)]) == 1
    assert f"Upload the reference files of {NEW} first" in capsys.readouterr().err

    assert main(["references", "--release", NEW, "--out", str(refs)]) == 0
    reference = ["upload-references", "--references", str(refs / "reference"), "--root", root]
    assert main(reference) == 0
    assert "dry run: 9 reference files" in capsys.readouterr().out
    assert not (two_releases.root / "reference" / NEW).exists()
    assert main([*reference, "--no-dry-run"]) == 0
    assert (two_releases.root / "reference" / NEW).is_dir()

    assert main(["rescore", *where, "--release", NEW, "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"2 records of {METHOD} scored again under {NEW}: 1 files" in printed
    assert "so a rerun: toy_reg." in printed
    scores = ["upload-rescored", "--rescored", str(out / "rescored"), "--root", root]
    assert main(scores) == 0
    assert not (two_releases.root / "rescored").exists(), "the dry run writes nothing"
    assert main([*scores, "--no-dry-run"]) == 0
    assert main([*scores, "--no-dry-run"]) == 0, "a second upload of the same files changes nothing"
    assert main([*scores, "--backup", "second"]) == 2

    source = RecordSource(two_releases.store(), METHOD, specs=_specs(NEW), release=NEW)
    assert set(source.rows.dataset) == {"toy_cost", "toy_multi"}
