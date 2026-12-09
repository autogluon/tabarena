"""From item folders to the files of one upload: nothing is lost and no value changes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from tabarena.run import RunEnv, read_arrays, read_record
from tabarena.store import PackError, layout, pack, read_manifest
from tabarena.store.pack import RECORD_COLUMNS, read_info

from .helpers import run


def _same(a, b) -> bool:
    return a.kind == b.kind and a.index.equals(b.index) and a.values.tobytes() == b.values.tobytes()


def test_an_upload_holds_one_file_per_split_and_tier_and_every_record(hosted):
    files = sorted(hosted.manifest["files"])
    binary, reg = (hosted.store().records("ToySystem", dataset=d).fit_key.iloc[0] for d in ("toy_binary", "toy_reg"))
    assert files == sorted(
        [
            layout.records_file("toy_binary", binary),
            layout.records_file("toy_reg", reg),
            layout.failures_file("toy_binary", binary),
            layout.failures_file("toy_reg", reg),
            *(f(d, k, 0, fold) for f in (layout.test_file, layout.fit_file, layout.children_file)
              for d, k, folds in (("toy_binary", binary, (0, 1)), ("toy_reg", reg, (0,))) for fold in folds),
        ]
    )  # fmt: skip
    assert hosted.manifest == read_manifest(hosted.packed)
    assert (hosted.manifest["records"], hosted.manifest["items"], hosted.manifest["ok"]) == (9, 7, 6)

    records = hosted.store().records("ToySystem")
    assert list(records.columns) == [c for c in RECORD_COLUMNS if c != "json"] + ["upload"]
    failed = records[records.status == "failed"]
    assert sorted(
        zip(failed.dataset, failed.config, failed.attempt, failed.governs, failed.exit_cause, strict=True)
    ) == [
        ("toy_binary", 2, 0, False, "exception"),
        ("toy_binary", 2, 1, True, "exception"),
        ("toy_reg", 3, 0, False, "preempted"),
    ]
    retried = records[(records.dataset == "toy_reg") & (records.config == 3) & records.governs].iloc[0]
    assert (retried.status, retried.attempt, retried.fit_key) == ("ok", 1, reg)
    assert set(failed.fit_key) == {binary, reg}, "a failure without a fit key is filed with its dataset's build"
    assert failed.test_file.isna().all() and records[records.status == "ok"].test_file.notna().all()

    logs = pq.ParquetFile(hosted.packed / layout.failures_file("toy_reg", reg)).read().to_pandas()
    assert logs.log.tolist() == ["the node went away\n"] and "json" not in logs


def test_the_arrays_of_every_config_come_back_bit_for_bit(hosted):
    store = hosted.store()
    for config in (0, 1):
        record = store.record(method="ToySystem", config=config, dataset="toy_binary", repeat=0, fold=1)
        folder = RunEnv(out=hosted.items).item_dir("ToySystem", f"toy_binary/r0_f1/c{config}/a0")
        assert record == read_record(folder)
        ran, held = read_arrays(folder), store.arrays(record, children=True)
        assert _same(ran.pred_test, held.pred_test)
        assert held.fit_rows.equals(ran.fit_rows)
        assert np.array_equal(ran.validation.fold_of, held.validation.fold_of)
        assert all(_same(a, b) for a, b in zip(ran.validation.oof, held.validation.oof, strict=True))
        assert len(held.children) == len(ran.children) >= 3
        assert all(_same(a, b) for a, b in zip(ran.children, held.children, strict=True))
        assert store.arrays(record).children == (), "the per-child tier is read on request"
    with pytest.raises(KeyError, match="no arrays"):
        store.arrays(store.record(method="ToySystem", config=2, dataset="toy_binary", repeat=0, fold=0))
    with pytest.raises(KeyError, match="no record"):
        store.record(method="ToySystem", config=7, dataset="toy_binary", repeat=0, fold=0)


def test_configs_with_other_sampled_rows_get_their_own_fit_file(toys):
    from tabarena.method import MethodEntry, MethodSettings, register_method
    from tabarena.pipeline import SYSTEM_PIPELINE, StratifiedSubsample
    from tests.tabarena.run.helpers import ToySystem

    class Sampled(ToySystem):
        settings = MethodSettings(
            name="ToySystem",
            pipeline=SYSTEM_PIPELINE.replace(sampler=StratifiedSubsample(max_rows=90)),
            seed_param=None,
        )

    run(toys, "ToySystem", "toy_binary", config=0)
    register_method(MethodEntry(name="ToySystem", cls=Sampled, configs=({}, {"folds": 3})), replace=True)
    run(toys, "ToySystem", "toy_binary", config=1)
    manifest = pack(toys / "items" / "ToySystem", toys / "packed")
    fit = sorted(name for name in manifest["files"] if ".fit" in name)
    assert [name.rsplit("/", 1)[1] for name in fit] == ["r0_f0.fit.1.parquet", "r0_f0.fit.parquet"]
    rows = [pq.ParquetFile(toys / "packed" / name).metadata.num_rows for name in fit]
    assert rows == [90, 160]


def test_pack_refuses_what_is_not_the_run(hosted, tmp_path):
    with pytest.raises(PackError, match="not empty"):
        pack(hosted.items / "ToySystem", hosted.packed)
    with pytest.raises(PackError, match="holds records of"):
        pack(tmp_path / "nothing", tmp_path / "out")
    folder = hosted.items / "ToySystem" / "toy_binary" / "r0_f0" / "c0" / "a0"
    frame = pd.read_parquet(folder / "test.parquet")
    frame.iloc[0, 1] += 1e-3
    frame.to_parquet(folder / "test.parquet")
    with pytest.raises(PackError, match="not the file its record states"):
        pack(hosted.items / "ToySystem", tmp_path / "again")


def test_a_run_and_its_rerun_pack_into_one_upload_in_which_the_last_attempt_governs(toys, tmp_path):
    run(toys, "ToySystem", "toy_binary", config=0)
    run(toys, "ToySystem", "toy_binary", config=2)  # raises
    rerun = tmp_path / "rerun"
    run(rerun, "ToySystem", "toy_binary", config=2, attempt=1)  # the same failure, as the attempt after it
    run(rerun, "ToySystem", "toy_binary", config=1, attempt=1)
    first = toys / "items" / "ToySystem"

    manifest = pack([first, rerun / "items" / "ToySystem"], tmp_path / "both")

    assert (manifest["records"], manifest["items"], manifest["ok"]) == (4, 3, 2)
    with pytest.raises(PackError, match="two records name the attempt"):
        pack([first, first], tmp_path / "twice")


def test_the_raw_info_of_a_method_is_kept_compressed(toys):
    from tabarena.run import recorder as recorder_module

    _, record = run(toys, "ToySystem", "toy_reg")
    folder = toys / "items" / "ToySystem" / "toy_reg" / "r0_f0" / "c0" / "a0"
    recorder_module.write_json(folder / "info.json", {"children": {"S1F1": {"val_score": 0.5}}})
    from tabarena.run import arrays

    record.predictions.files["info.json"] = arrays.sha256_file(folder / "info.json")
    recorder_module.write_json(folder / "record.json", record.model_dump_json(indent=1))
    manifest = pack(toys / "items" / "ToySystem", toys / "packed")
    name = layout.info_file("toy_reg", record.item.fit_key, 0, 0)
    assert name in manifest["files"]
    assert read_info(toys / "packed" / name) == {"c0": {"children": {"S1F1": {"val_score": 0.5}}}}
