"""A study: packed apart from the leaderboard, uploaded beside it, read by a store of its own."""

from __future__ import annotations

import dataclasses
import json
import shutil

import numpy as np
import pytest
from data_foundry.release import get_release

from tabarena.run import sampled_rows
from tabarena.simulation.task_scored import TaskScoredEnsembleScorer
from tabarena.store import (
    PackError,
    RecordSource,
    ResultStore,
    UploadRef,
    VerificationError,
    layout,
    mismatches,
    pack,
    repository_of,
    rescore,
    sides_of,
    upload,
    write_references,
)
from tabarena.store.cli import main
from tabarena.store.folder import folder_bucket

from .helpers import ARENA, RELEASE, register_toys, release, run


@pytest.fixture
def mixed(toys):
    """ToySystem on one split: the item of the leaderboard, and the same config under two more seeds in a study."""
    run(toys, "ToySystem", "toy_binary")
    for replicate in (1, 2):
        run(toys, "ToySystem", "toy_binary", seed_replicate=replicate, study_name="seeds")
    write_references(RELEASE, toys / "bucket", datasets=["toy_binary"])
    return toys


def test_a_folder_with_the_leaderboard_and_a_study_is_packed_one_at_a_time(mixed):
    items = mixed / "items" / "ToySystem"
    with pytest.raises(PackError, match="records of the leaderboard, the study seeds"):
        pack(items, mixed / "both")
    leaderboard = pack(items, mixed / "packed-leaderboard", study="")
    study = pack(items, mixed / "packed-study", study="seeds")
    assert (leaderboard["study"], leaderboard["records"]) == ("", 1)
    assert (study["study"], study["records"]) == ("seeds", 2)


def test_a_study_is_uploaded_beside_the_leaderboard_and_never_as_its_live_upload(mixed):
    items = mixed / "items" / "ToySystem"
    pack(items, mixed / "packed-leaderboard", study="")
    pack(items, mixed / "packed-study", study="seeds")
    bucket = folder_bucket(mixed / "bucket")
    first = upload(mixed / "packed-leaderboard", arena=ARENA, method="ToySystem", bucket=bucket)
    second = upload(mixed / "packed-study", arena=ARENA, method="ToySystem", bucket=bucket)

    assert second.arena == layout.study_arena(ARENA, "seeds") == f"{ARENA}.study/seeds"
    assert second.prefix.startswith(f"artifacts/{ARENA}.study/seeds/ToySystem/")
    store = ResultStore(mixed / "bucket", ARENA)
    assert store.live("ToySystem") == first
    assert set(store.records("ToySystem").seed_replicate) == {0}

    seeds = store.of_study("seeds")
    assert seeds.live("ToySystem") == second
    assert set(seeds.records("ToySystem").seed_replicate) == {1, 2}
    record = seeds.record(method="ToySystem", config=0, dataset="toy_binary", repeat=0, fold=0, seed_replicate=2)
    assert record.item.study == "seeds"
    seeds.verify(record)
    assert seeds.of_study("").live("ToySystem") == first
    with pytest.raises(FileNotFoundError):
        store.of_study("other").live("ToySystem")
    with pytest.raises(ValueError, match="is the key of a study"):
        ResultStore(mixed / "bucket", second.arena)


def test_a_study_laid_where_the_leaderboard_results_are_is_refused_by_the_reader(mixed):
    pack(mixed / "items" / "ToySystem", mixed / "packed-study", study="seeds")
    wrong = UploadRef.new(ARENA, "ToySystem")
    shutil.copytree(mixed / "packed-study", mixed / "bucket" / wrong.prefix)
    store = ResultStore(mixed / "bucket", ARENA)
    with pytest.raises(VerificationError, match="results of the study seeds and is kept with those of the leaderboard"):
        store.records("ToySystem", upload=wrong.upload)


def test_the_commands_name_the_study_of_an_upload(mixed, capsys):
    items, packed, root = str(mixed / "items" / "ToySystem"), str(mixed / "packed-study"), str(mixed / "bucket")
    assert main(["pack", "--items", items, "--out", packed, "--study", "seeds"]) == 0
    assert "ToySystem in the study seeds: 2 records" in capsys.readouterr().out
    send = ["upload", "--run", packed, "--arena", ARENA, "--method", "ToySystem", "--root", root]
    assert main(send) == 0
    assert f"{root}/artifacts/{ARENA}.study/seeds/ToySystem/<new upload id>" in capsys.readouterr().out
    assert main([*send, "--no-dry-run"]) == 0
    assert "is the live upload of the study seeds of ToySystem" in capsys.readouterr().out
    verify = ["verify", "--arena", ARENA, "--method", "ToySystem", "--root", root, "--study", "seeds"]
    assert main(verify) == 0
    assert "2 of 2 records of ToySystem hold against the reference" in capsys.readouterr().out
    assert main(["pack", "--items", items, "--out", str(mixed / "packed-leaderboard"), "--study", ""]) == 0
    assert "ToySystem: 1 records" in capsys.readouterr().out


SAMPLE = {"max_rows": 60, "max_cells": None, "min_rows": 1}


@pytest.fixture
def sampled(toys):
    """ToyCalibrated in a study that predicts 60 of the 200 test rows of a split, with two configs."""
    for config in (0, 1):
        run(toys, "ToyCalibrated", "toy_multi", config=config, study_name="small", test_sample=SAMPLE)
    write_references(RELEASE, toys / "bucket", datasets=["toy_multi"])
    pack(toys / "items" / "ToyCalibrated", toys / "packed", study="small")
    upload(toys / "packed", arena=ARENA, method="ToyCalibrated", bucket=folder_bucket(toys / "bucket"))
    return ResultStore(toys / "bucket", ARENA).of_study("small")


def test_a_study_on_a_sample_of_the_test_side_is_verified_against_a_new_draw(sampled):
    record = sampled.record(method="ToyCalibrated", config=0, dataset="toy_multi", repeat=0, fold=0)
    held, reference = sampled.arrays(record), sampled.reference(record)
    drawn = sampled_rows(SAMPLE, reference.test_index(), seed=record.seeds.data)

    assert (record.data.n_test_rows, record.data.test_sample, len(drawn)) == (60, SAMPLE, 60)
    assert np.array_equal(held.pred_test.index, reference.positions("test")[drawn])
    sampled.verify(record)
    sampled.verify(record, against="container")
    assert mismatches(record, held, reference) == []

    def stating(sample):
        return record.model_copy(update={"data": record.data.model_copy(update={"test_sample": sample})})

    # the rows a record holds are the rows its sample draws: no sample, or another one, is another set of rows
    for other in (None, {**SAMPLE, "max_rows": 61}):
        assert [line.split(":")[0] for line in mismatches(stating(other), held, reference)] == [
            "test rows",
            "test_labels_hash",
        ]
    other_seed = record.model_copy(update={"seeds": dataclasses.replace(record.seeds, data=record.seeds.data + 1)})
    assert "test rows" in [line.split(":")[0] for line in mismatches(other_seed, held, reference)]
    # the leaderboard predicts every test row: a record of the leaderboard that states a sample is no record of it
    on_leaderboard = record.model_copy(update={"item": record.item.model_copy(update={"study": ""})})
    assert [line.split(":")[0] for line in mismatches(on_leaderboard, held, reference)] == ["test_sample"]
    assert "the leaderboard predicts every row" in mismatches(on_leaderboard, held, reference)[0]
    named_none = [line for line in mismatches(stating({"max_rows": 0}), held, reference) if "names no sample" in line]
    assert len(named_none) == 1 and named_none[0].startswith("test_sample: the record states {'max_rows': 0}")


def test_a_sample_of_a_task_with_units_of_rows_holds_whole_units_and_is_verified(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch, grouped=True)
    sample = {"max_rows": 80, "max_cells": None, "min_rows": 1}
    run(tmp_path, "ToySystem", "toy_group", study_name="small", test_sample=sample)
    write_references(RELEASE, tmp_path / "bucket", datasets=["toy_group"])
    pack(tmp_path / "items" / "ToySystem", tmp_path / "packed", study="small")
    upload(tmp_path / "packed", arena=ARENA, method="ToySystem", bucket=folder_bucket(tmp_path / "bucket"))
    store = ResultStore(tmp_path / "bucket", ARENA).of_study("small")

    record = store.record(method="ToySystem", config=0, dataset="toy_group", repeat=0, fold=0)
    held, reference = store.arrays(record), store.reference(record)

    assert record.status == "ok" and record.data.test_sample == sample
    units = get_release(RELEASE).task("toy_group").split(0, 0).test().groups
    predicted = set(held.pred_test.index)
    assert 0 < len(predicted) <= 80 < len(reference.positions("test")) == len(units)
    inside = units.index.isin(predicted)  # a unit is in the sample with every row or with none
    assert inside.sum() == len(predicted) and set(units[inside]).isdisjoint(units[~inside])
    assert units[inside].nunique() == 8, "ten rows a unit: the units that fit into 80 rows"
    store.verify(record)
    store.verify(record, against="container")
    assert mismatches(record, held, reference) == []
    assert rescore(record, held, reference, reference.train_rows(held.fit_rows.to_numpy())) == record.scores


def test_the_stored_predictions_of_a_sample_are_scored_again_and_ensembled_on_its_rows(sampled):
    record = sampled.record(method="ToyCalibrated", config=0, dataset="toy_multi", repeat=0, fold=0)
    held, reference = sampled.arrays(record), sampled.reference(record)
    train = reference.train_rows(held.fit_rows.to_numpy())

    assert rescore(record, held, reference, train) == record.scores
    split = get_release(RELEASE).task("toy_multi").split(0, 0)
    assert rescore(record, held, split, split.train()) == record.scores, "the split of the container scores the same"
    # only a record that states its sample is scored on fewer rows than the test side has
    whole = record.model_copy(update={"data": record.data.model_copy(update={"test_sample": None})})
    with pytest.raises(ValueError, match="the scorer is bound to"):
        rescore(whole, held, reference, train)
    assert set(sampled.rows(record, "test").index) == set(held.pred_test.index)

    source = RecordSource(sampled, "ToyCalibrated")
    repo, sides = repository_of([source]), sides_of([source])
    assert len(sides["toy_multi", 0].test_rows) == 60
    scorer = TaskScoredEnsembleScorer(repo, sides, ensembler_kwargs={"ensemble_size": 10})
    results = source.results().set_index("framework")
    for config in (0, 1):
        alone = scorer.evaluate_task("toy_multi", 0, [f"ToyCalibrated_c{config}"])
        assert alone["metric_error"] == results.loc[f"ToyCalibrated_c{config}"].metric_error
    both = scorer.evaluate_task("toy_multi", 0, ["ToyCalibrated_c0", "ToyCalibrated_c1"])
    assert np.isfinite(both["metric_error"])
    # a side that does not state a sample is scored as the whole test side, which 60 rows are not
    whole = {key: dataclasses.replace(side, sampled=False) for key, side in sides.items()}
    with pytest.raises(ValueError, match="the scorer is bound to"):
        TaskScoredEnsembleScorer(repo, whole).evaluate_task("toy_multi", 0, ["ToyCalibrated_c0"])


def test_a_record_of_the_leaderboard_that_states_a_sample_is_not_packed(toys):
    item, record = run(toys, "ToySystem", "toy_binary")
    assert record.status == "ok"
    file = toys / "items" / "ToySystem" / item.key / "record.json"
    stated = json.loads(file.read_text())
    stated["data"]["test_sample"] = SAMPLE
    file.write_text(json.dumps(stated))

    with pytest.raises(PackError, match="1 records of the leaderboard state a sample of the test side"):
        pack(toys / "items" / "ToySystem", toys / "packed", study="")
