"""Tests for the BeyondArena (Data Foundry) metadata workflow.

These avoid the optional ``data-foundry`` dependency and any network access by
patching the reference-metadata loader / materialization helpers on the
``tabarena.legacy.benchmark.task.data_foundry`` package (the source imports them lazily
from there at call time).
"""

from __future__ import annotations

import pandas as pd
import pytest

from tabarena.legacy.benchmark.task.metadata import (
    SplitMetadata,
    TabArenaTaskMetadata,
    TaskMetadataCollection,
)
from tabarena.legacy.benchmark.task.user_task import UserTask

# ---------------------------------------------------------------------------
# UserTask: portable (path-free) vs explicit-path task_id_str
# ---------------------------------------------------------------------------


def test_standardized_task_id_str_has_no_path():
    """A task with no explicit cache path serializes without a path segment."""
    task_id_str = UserTask(task_name="ds/uuid").task_id_str
    assert task_id_str.split("|")[:3] == ["UserTask", str(UserTask(task_name="ds/uuid").task_id), "ds/uuid"]
    assert len(task_id_str.split("|")) == 3


def test_custom_path_task_id_str_includes_path_and_roundtrips():
    task = UserTask(task_name="ds/uuid", task_cache_path="/custom/cache")
    assert task.task_id_str.endswith("|/custom/cache")
    restored = UserTask.from_task_id_str(task.task_id_str)
    assert str(restored.task_cache_path) == str(task.task_cache_path) == "/custom/cache"


def test_portable_task_id_str_roundtrips_to_ambient_cache():
    task = UserTask(task_name="ds/uuid")
    restored = UserTask.from_task_id_str(task.task_id_str)
    # No baked path: resolves against the ambient OpenML cache on both sides.
    assert restored.task_cache_path == task.task_cache_path
    assert restored.task_id == task.task_id


# ---------------------------------------------------------------------------
# TaskMetadataCollection.from_preset("BeyondArena"): loading + filtering + resolution
# ---------------------------------------------------------------------------


def _ref_task(
    *,
    dataset_name: str,
    problem_type: str = "binary",
    uri: str | None = None,
) -> TabArenaTaskMetadata:
    uri = uri if uri is not None else f"{dataset_name}/uuid-{dataset_name}"
    sm = SplitMetadata(
        repeat=0,
        fold=0,
        num_instances_train=80,
        num_instances_test=20,
        num_instance_groups_train=80,
        num_instance_groups_test=20,
        num_classes_train=2,
        num_classes_test=2,
        num_features_train=5,
        num_features_test=5,
    )
    return TabArenaTaskMetadata(
        dataset_name=dataset_name,
        problem_type=problem_type,
        is_classification=(problem_type != "regression"),
        target_name="target",
        eval_metric="roc_auc",
        splits_metadata={sm.split_index: sm},
        split_time_horizon=None,
        split_time_horizon_unit=None,
        stratify_on=None,
        time_on=None,
        group_on=None,
        group_time_on=None,
        group_labels=None,
        multiclass_min_n_classes_over_splits=2,
        multiclass_max_n_classes_over_splits=2,
        class_consistency_over_splits=True,
        num_instances=100,
        num_features=5,
        num_classes=2,
        num_instance_groups=100,
        tabarena_task_name=f"Task-{dataset_name}",
        task_id_str=f"UserTask|1|{uri}",
        data_foundry_uri=uri,
    )


def _reference_df() -> pd.DataFrame:
    tasks = [
        _ref_task(dataset_name="ds_bin", problem_type="binary"),
        _ref_task(dataset_name="ds_reg", problem_type="regression"),
    ]
    return pd.concat([t.to_dataframe() for t in tasks], ignore_index=True)


@pytest.fixture
def patched_data_foundry(monkeypatch):
    """Patch the lazily-imported data_foundry helpers; record materialize calls."""
    import tabarena.legacy.benchmark.task.data_foundry as df_pkg

    class _DummyCollection:
        name = "BeyondArena"

    monkeypatch.setattr(df_pkg, "get_beyond_arena_collection", _DummyCollection)
    monkeypatch.setattr(
        df_pkg,
        "load_reference_metadata",
        lambda **_: _reference_df(),
    )

    materialized: list[str] = []

    def _fake_materialize(*, collection, task_id_str, data_foundry_uri, **_):
        materialized.append(data_foundry_uri)
        return f"materialized::{data_foundry_uri}"

    monkeypatch.setattr(df_pkg, "materialize_task", _fake_materialize)
    return materialized


def test_inspection_without_materialize_does_not_download(patched_data_foundry):
    result = TaskMetadataCollection.from_preset("BeyondArena")

    assert {m.dataset_name for m in result} == {"ds_bin", "ds_reg"}
    assert patched_data_foundry == []  # nothing materialized / downloaded
    for m in result:
        # Reference ids are already portable (path-free) — left untouched.
        assert m.task_id_str == f"UserTask|1|{m.data_foundry_uri}"


def test_problem_type_filter_then_materialize(patched_data_foundry):
    result = TaskMetadataCollection.from_preset("BeyondArena").subset_tasks(problem_types=["binary"]).materialize()

    assert [m.dataset_name for m in result] == ["ds_bin"]
    # Only the surviving task is materialized, by its data_foundry_uri.
    assert patched_data_foundry == ["ds_bin/uuid-ds_bin"]
    assert result[0].task_id_str == "materialized::ds_bin/uuid-ds_bin"


def test_dataset_names_filter(patched_data_foundry):
    result = TaskMetadataCollection.from_preset("BeyondArena").subset_tasks(dataset_names=["ds_reg"])

    assert [m.dataset_name for m in result] == ["ds_reg"]


def test_prebuilt_collection_matches_preset_and_carries_predicates(patched_data_foundry):
    """`BeyondArenaTaskMetadataCollection()` == `from_preset("BeyondArena")`, predicates attached."""
    from tabarena.legacy.benchmark.task.metadata import BeyondArenaTaskMetadataCollection

    result = BeyondArenaTaskMetadataCollection()
    assert isinstance(result, TaskMetadataCollection)
    assert {m.dataset_name for m in result} == {"ds_bin", "ds_reg"}
    assert patched_data_foundry == []  # inspection only, still no download
    # The suite's default predicates come attached -> `subset=` needs no `predicates=`.
    assert [m.dataset_name for m in result.subset_tasks(subset="binary")] == ["ds_bin"]


def test_custom_metadata_passthrough_skips_reference_and_materialization(patched_data_foundry):
    """Passing custom metadata bypasses the reference loader; non-DF tasks aren't materialized."""
    custom = _ref_task(dataset_name="my_custom")
    custom.data_foundry_uri = None  # a user-supplied task, not from data_foundry

    result = TaskMetadataCollection.from_source([custom]).materialize()

    assert [m.dataset_name for m in result] == ["my_custom"]  # reference table was NOT loaded
    assert patched_data_foundry == []  # nothing to materialize without a data_foundry_uri


def test_from_preset_records_the_suite(patched_data_foundry):
    result = TaskMetadataCollection.from_preset("BeyondArena")
    assert result.preset == "BeyondArena"
    assert result.subset_tasks(problem_types=["binary"]).preset == "BeyondArena"


def test_with_preset_makes_a_rebuilt_collection_materializable(patched_data_foundry):
    """A collection rebuilt from serialized tasks cannot materialize; rebinding the preset fixes that."""
    rebuilt = TaskMetadataCollection.from_source(TaskMetadataCollection.from_preset("BeyondArena").to_dataframe())
    assert rebuilt.preset is None
    rebuilt.materialize()  # in-memory source: a silent no-op
    assert patched_data_foundry == []

    bound = rebuilt.with_preset("BeyondArena")
    bound.subset_tasks(problem_types=["binary"]).materialize()
    assert patched_data_foundry == ["ds_bin/uuid-ds_bin"]


# ---------------------------------------------------------------------------
# Regenerated reference metadata: invalidated when the collection's containers change
# ---------------------------------------------------------------------------


def _collection_of(name: str, uris: list[str]):
    import types
    from pathlib import PurePosixPath

    entries = tuple(types.SimpleNamespace(relative_path=PurePosixPath(uri)) for uri in uris)
    return types.SimpleNamespace(name=name, entries=entries)


@pytest.mark.parametrize(
    ("cached_uris", "regenerated"),
    [(["ds_a/uuid-1", "ds_b/uuid-1"], False), (["ds_a/uuid-0", "ds_b/uuid-1"], True)],
)
def test_regenerated_reference_metadata_is_rebuilt_for_other_containers(
    monkeypatch, tmp_path, cached_uris, regenerated
):
    """A cached CSV listing other containers than the collection (rebuilt under new UUIDs) is regenerated."""
    import tabarena.legacy.benchmark.task.data_foundry.beyond_arena as ba

    cached = tmp_path / "Custom_tasks_metadata.csv"
    pd.DataFrame({"data_foundry_uri": cached_uris, "marker": "cached"}).to_csv(cached, index=False)
    monkeypatch.setattr(ba, "_generated_metadata_cache_path", lambda _name: cached)
    monkeypatch.setattr(ba, "reference_metadata_package_path", lambda _name: tmp_path / "missing.csv")
    calls: list = []

    def _fake_generate(*, collection, out_path, **_):
        calls.append(collection.name)
        pd.DataFrame({"data_foundry_uri": ["ds_a/uuid-1", "ds_b/uuid-1"], "marker": "fresh"}).to_csv(
            out_path, index=False
        )
        return out_path

    monkeypatch.setattr(ba, "generate_reference_metadata", _fake_generate)
    df = ba.load_reference_metadata(collection=_collection_of("Custom", ["ds_a/uuid-1", "ds_b/uuid-1"]))

    assert (calls == ["Custom"]) is regenerated
    assert set(df["marker"]) == {"fresh" if regenerated else "cached"}


def test_regenerated_reference_metadata_by_name_only_is_trusted(monkeypatch, tmp_path):
    """Looked up by name with a lazy factory, the cached CSV is used without building the collection."""
    import tabarena.legacy.benchmark.task.data_foundry.beyond_arena as ba

    cached = tmp_path / "Custom_tasks_metadata.csv"
    pd.DataFrame({"data_foundry_uri": ["ds_a/uuid-0"]}).to_csv(cached, index=False)
    monkeypatch.setattr(ba, "_generated_metadata_cache_path", lambda _name: cached)
    monkeypatch.setattr(ba, "reference_metadata_package_path", lambda _name: tmp_path / "missing.csv")

    def _factory():
        raise AssertionError("the collection must not be built on the cached path")

    df = ba.load_reference_metadata(collection_name="Custom", collection_factory=_factory)
    assert list(df["data_foundry_uri"]) == ["ds_a/uuid-0"]
