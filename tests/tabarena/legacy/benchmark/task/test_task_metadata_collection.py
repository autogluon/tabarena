"""Tests for `TaskMetadataCollection` — a list[TabArenaTaskMetadata] plus derived views."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabarena.legacy.benchmark.task import UserTask
from tabarena.legacy.benchmark.task.metadata import (
    SplitMetadata,
    TabArenaTaskMetadata,
    TaskMetadataCollection,
)

# ---------------------------------------------------------------------------
# Helpers (mirror tst/benchmark/task/test_metadata_bundle.py)
# ---------------------------------------------------------------------------


def _split_meta(repeat: int = 0, fold: int = 0, num_instances_train: int = 80) -> SplitMetadata:
    return SplitMetadata(
        repeat=repeat,
        fold=fold,
        num_instances_train=num_instances_train,
        num_instances_test=20,
        num_instance_groups_train=num_instances_train,
        num_instance_groups_test=20,
        num_classes_train=2,
        num_classes_test=2,
        num_features_train=5,
        num_features_test=5,
    )


def _task_meta(
    *,
    dataset_name: str = "test_ds",
    problem_type: str = "binary",
    task_id_str: str | None = "360",
    num_features: int = 5,
    num_classes: int = 2,
    splits: list[SplitMetadata] | None = None,
) -> TabArenaTaskMetadata:
    if splits is None:
        splits = [_split_meta(repeat=0, fold=0)]
    splits_metadata = {sm.split_index: sm for sm in splits}
    return TabArenaTaskMetadata(
        dataset_name=dataset_name,
        problem_type=problem_type,
        is_classification=(problem_type != "regression"),
        target_name="target",
        eval_metric="roc_auc",
        splits_metadata=splits_metadata,
        split_time_horizon=None,
        split_time_horizon_unit=None,
        stratify_on=None,
        time_on=None,
        group_on=None,
        group_time_on=None,
        group_labels=None,
        multiclass_min_n_classes_over_splits=num_classes,
        multiclass_max_n_classes_over_splits=num_classes,
        class_consistency_over_splits=True,
        num_instances=100,
        num_features=num_features,
        num_classes=num_classes,
        num_instance_groups=100,
        tabarena_task_name=dataset_name,
        task_id_str=task_id_str,
    )


def _unrolled(ttm: TabArenaTaskMetadata) -> list[TabArenaTaskMetadata]:
    """Mirror the bundle: one entry per split."""
    return ttm.unroll_splits()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestListLike:
    def test_len_iter_getitem_tasks(self):
        tasks = [_task_meta(dataset_name="a"), _task_meta(dataset_name="b")]
        c = TaskMetadataCollection(tasks)
        assert len(c) == 2
        assert c[0].dataset_name == "a"
        assert [t.dataset_name for t in c] == ["a", "b"]
        assert c.tasks == tasks

    def test_empty(self):
        c = TaskMetadataCollection([])
        assert len(c) == 0
        assert c.dataset_names() == []
        assert c.dataset_fold_repeats() == []
        assert c.per_dataset_frame().empty
        assert c.dataset_to_tid() == {}


class TestNativeViews:
    def test_dataset_names_dedup_and_order(self):
        # 3 unrolled splits of "a" then 1 of "b" -> ["a", "b"]
        tasks = _unrolled(_task_meta(dataset_name="a", splits=[_split_meta(fold=f) for f in range(3)]))
        tasks += _unrolled(_task_meta(dataset_name="b"))
        c = TaskMetadataCollection(tasks)
        assert c.dataset_names() == ["a", "b"]

    def test_dataset_fold_repeats_from_splits(self):
        splits = [_split_meta(repeat=r, fold=f) for r in range(2) for f in range(3)]  # 2x3
        c = TaskMetadataCollection(_unrolled(_task_meta(dataset_name="a", splits=splits)))
        dfr = c.dataset_fold_repeats()
        assert len(dfr) == 6
        assert set(dfr) == {("a", f, r) for r in range(2) for f in range(3)}

    def test_task_grid_exposes_warehouse_predicate_columns(self):
        # task_grid carries the warehouse columns (None for tasks that don't set them, e.g.
        # TabArena v0.1) so arena-specific predicates (BeyondArena) can read them.
        c = TaskMetadataCollection(_unrolled(_task_meta(dataset_name="a")))
        grid = c.task_grid()
        for col in (
            "task_type",
            "num_cols_after_preprocessing",
            "num_text_cols",
            "num_high_cardinality_cats",
            "group_labels",
        ):
            assert col in grid.columns

    def test_per_dataset_frame_one_row_per_dataset_native_columns(self):
        tasks = _unrolled(_task_meta(dataset_name="a", num_features=7, splits=[_split_meta(fold=f) for f in range(3)]))
        tasks += _unrolled(_task_meta(dataset_name="b", problem_type="regression", num_features=4))
        frame = TaskMetadataCollection(tasks).per_dataset_frame()
        assert len(frame) == 2  # collapsed across the 3 splits of "a"
        # native column names + a `dataset` key
        for col in ("dataset", "problem_type", "num_features", "num_classes"):
            assert col in frame.columns
        by_ds = frame.set_index("dataset")
        assert by_ds.loc["a", "num_features"] == 7
        assert by_ds.loc["b", "problem_type"] == "regression"

    def test_per_dataset_frame_max_train_rows_is_max_over_splits(self):
        # Uneven split sizes (e.g. temporal/grouped splits) -> the per-dataset max, not the mean.
        splits = [_split_meta(fold=f, num_instances_train=size) for f, size in enumerate([50, 200, 110])]
        tasks = _unrolled(_task_meta(dataset_name="a", splits=splits))
        tasks += _unrolled(_task_meta(dataset_name="b"))  # single split of 80
        frame = TaskMetadataCollection(tasks).per_dataset_frame().set_index("dataset")
        assert frame.loc["a", "max_train_rows"] == 200
        assert frame.loc["b", "max_train_rows"] == 80

    def test_task_grid_max_train_rows_is_max_over_splits(self):
        # The grid is what the size buckets are evaluated on, so it must carry the same per-dataset
        # maximum as per_dataset_frame. A mean would drop a temporal dataset whose training split
        # shrinks across repeats into a smaller bucket than its largest split belongs to.
        splits = [_split_meta(fold=f, num_instances_train=size) for f, size in enumerate([50, 200, 110])]
        tasks = _unrolled(_task_meta(dataset_name="a", splits=splits))
        tasks += _unrolled(_task_meta(dataset_name="b"))  # single split of 80
        collection = TaskMetadataCollection(tasks)
        grid = collection.task_grid()
        assert (grid.loc[grid["dataset"] == "a", "max_train_rows"] == 200).all()
        assert (grid.loc[grid["dataset"] == "b", "max_train_rows"] == 80).all()
        per_dataset = collection.per_dataset_frame().set_index("dataset")["max_train_rows"]
        assert (grid["max_train_rows"].to_numpy() == per_dataset.loc[grid["dataset"]].to_numpy()).all()

    def test_subsets_keep_the_full_collection_max_train_rows(self):
        # A temporal dataset whose last split trains on more rows (sf_permit_time on BeyondArena:
        # 108k on a later split, 91k on the core ones). Cutting the collection to its first splits,
        # as an evaluation scoped to the core splits does, must not move it into a smaller bucket.
        splits = [_split_meta(fold=f, num_instances_train=size) for f, size in enumerate([90_000, 90_784, 108_379])]
        collection = TaskMetadataCollection(_unrolled(_task_meta(dataset_name="grows", splits=splits)))
        first_two = collection.subset([("grows", 0, 0), ("grows", 1, 0)])
        assert first_two.dataset_fold_repeats() == [("grows", 0, 0), ("grows", 1, 0)]
        assert set(first_two.task_grid()["max_train_rows"]) == {108_379}
        assert first_two.per_dataset_frame().set_index("dataset").loc["grows", "max_train_rows"] == 108_379
        # Further subsets and a filter step inherit it too; a fresh collection over the same splits does not.
        assert first_two.subset([("grows", 0, 0)]).task_grid()["max_train_rows"].iloc[0] == 108_379
        assert first_two.subset_tasks(split_indices=["r0f0"]).task_grid()["max_train_rows"].iloc[0] == 108_379
        assert TaskMetadataCollection(first_two.tasks).task_grid()["max_train_rows"].iloc[0] == 90_784


def _legacy_row(
    *,
    dataset: str = "ds",
    tid: int = 363612,
    problem_type: str = "binary",
    n_features: int = 7,
    n_classes: int = 2,
    n_folds: int = 3,
    n_repeats: int = 1,
    n_instances: int = 100,
) -> dict:
    """One row in the `load_task_metadata` (legacy) format."""
    return {
        "dataset": dataset,
        "name": dataset,
        "tid": tid,
        "problem_type": problem_type,
        "n_features": n_features,
        "n_classes": n_classes,
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "NumberOfInstances": n_instances,
        "n_samples_train_per_fold": int(n_instances * 2 / 3),
        "n_samples_test_per_fold": int(n_instances / 3),
        "target_feature": "target",
    }


class TestFromLegacyDf:
    def test_basic_reconstruction(self):
        df = pd.DataFrame([_legacy_row(dataset="a", n_features=7, n_classes=2)])
        c = TaskMetadataCollection.from_legacy_df(df)
        assert isinstance(c, TaskMetadataCollection)
        t = c.tasks[0]
        assert t.dataset_name == "a" and t.tabarena_task_name == "a"
        assert t.problem_type == "binary" and t.is_classification is True
        assert t.num_features == 7 and t.num_classes == 2
        assert t.target_name == "target"
        assert t.task_id_str == "363612"
        assert t.eval_metric == "roc_auc"  # derived from problem_type

    def test_splits_expanded(self):
        df = pd.DataFrame([_legacy_row(n_folds=3, n_repeats=2)])
        c = TaskMetadataCollection.from_legacy_df(df)
        assert len(c.dataset_fold_repeats()) == 6  # 3 folds x 2 repeats

    def test_eval_metric_derivation(self):
        df = pd.DataFrame([_legacy_row(problem_type="regression", n_classes=0)])
        t = TaskMetadataCollection.from_legacy_df(df).tasks[0]
        assert t.eval_metric == "rmse"
        assert t.is_classification is False
        assert t.num_classes == -1  # regression normalized to the schema's -1 (from legacy 0)

    def test_lossy_fields_are_none(self):
        t = TaskMetadataCollection.from_legacy_df(pd.DataFrame([_legacy_row()])).tasks[0]
        assert t.has_text is None
        assert t.domain is None
        assert t.group_on is None
        assert t.multiclass_max_n_classes_over_splits is None

    def test_missing_required_column_raises(self):
        df = pd.DataFrame([_legacy_row()]).drop(columns=["n_folds"])
        with pytest.raises(ValueError, match="missing required columns"):
            TaskMetadataCollection.from_legacy_df(df)

    def test_roundtrip_preserves_kept_fields(self):
        df = pd.DataFrame([_legacy_row(dataset="a", n_features=7, n_folds=3, n_repeats=2)])
        legacy_again = TaskMetadataCollection.from_legacy_df(df).to_legacy_df()
        row = legacy_again.iloc[0]
        assert row["dataset"] == "a"
        assert row["n_features"] == 7
        assert row["n_folds"] == 3
        assert row["n_repeats"] == 2
        assert row["tid"] == 363612


class TestLegacyBoundary:
    def test_dataset_to_tid_parses_task_id_str(self):
        tasks = [
            _task_meta(dataset_name="a", task_id_str="363612"),
            _task_meta(dataset_name="b", task_id_str="UserTask|9900335484|ds/uuid"),
        ]
        assert TaskMetadataCollection(tasks).dataset_to_tid() == {"a": 363612, "b": 9900335484}

    def test_to_legacy_df_delegates(self):
        c = TaskMetadataCollection(_unrolled(_task_meta(splits=[_split_meta(fold=f) for f in range(3)])))
        legacy = c.to_legacy_df()
        assert isinstance(legacy, pd.DataFrame)
        assert len(legacy) == 1  # one row per dataset
        for col in ("dataset", "tid", "n_folds", "n_features"):
            assert col in legacy.columns
        assert legacy.iloc[0]["n_folds"] == 3


class TestSubset:
    def test_keeps_requested_splits_and_drops_unrequested_tasks(self):
        a = _task_meta(dataset_name="a", splits=[_split_meta(repeat=r, fold=f) for r in range(2) for f in range(2)])
        b = _task_meta(dataset_name="b", splits=[_split_meta(fold=0)])
        c = TaskMetadataCollection([a, b])
        # Keep two of a's four splits; b is not requested, so it drops out entirely.
        sub = c.subset([("a", 0, 0), ("a", 1, 1)])
        assert sub.dataset_names() == ["a"]
        assert set(sub.dataset_fold_repeats()) == {("a", 0, 0), ("a", 1, 1)}

    def test_invalid_triplet_raises(self):
        c = TaskMetadataCollection([_task_meta(dataset_name="a", splits=[_split_meta(fold=0)])])
        with pytest.raises(ValueError, match="not splits of this collection"):
            c.subset([("a", 1, 0)])


class TestSubsetToTids:
    def test_keeps_every_split_of_the_listed_tids(self):
        a = _task_meta(dataset_name="a", task_id_str="363612", splits=[_split_meta(fold=f) for f in range(3)])
        b = _task_meta(dataset_name="b", task_id_str="UserTask|9900335484|b/uuid")
        c = TaskMetadataCollection(_unrolled(a) + _unrolled(b))
        sub = c.subset_to_tids({363612, 12345})  # a tid the collection lacks is ignored
        assert sub.dataset_names() == ["a"]
        assert set(sub.dataset_fold_repeats()) == {("a", f, 0) for f in range(3)}
        assert c.subset_to_tids([9900335484]).dataset_names() == ["b"]

    def test_legacy_df_of_the_subset_is_the_collections_row(self):
        a = _task_meta(dataset_name="a", task_id_str="363612", splits=[_split_meta(fold=f) for f in range(3)])
        b = _task_meta(dataset_name="b", task_id_str="363613")
        c = TaskMetadataCollection(_unrolled(a) + _unrolled(b))
        pd.testing.assert_frame_equal(c.subset_to_tids([363612]).to_legacy_df(), c.to_legacy_df().iloc[[0]])


class TestSubsetToJobs:
    class _StubExperiment:
        model_constraints = None

        def __init__(self, name: str):
            self.name = name

    def _job(self, name, dataset, fold, repeat=0):
        from tabarena.legacy.benchmark.experiment.job import Job

        return Job.create(self._StubExperiment(name), dataset, fold=fold, repeat=repeat)

    def test_keeps_only_the_jobs_splits_deduped(self):
        a = _task_meta(dataset_name="a", splits=[_split_meta(repeat=r, fold=f) for r in range(2) for f in range(2)])
        b = _task_meta(dataset_name="b", splits=[_split_meta(fold=0)])
        c = TaskMetadataCollection([a, b])
        # Two experiments share (a, 0, 0); b is never touched, so it drops out.
        jobs = [
            self._job("e1", "a", 0, 0),
            self._job("e2", "a", 0, 0),
            self._job("e1", "a", 1, 1),
        ]
        sub = c.subset_to_jobs(jobs)
        assert sub.dataset_names() == ["a"]
        assert set(sub.dataset_fold_repeats()) == {("a", 0, 0), ("a", 1, 1)}

    def test_metadata_for_jobs_one_per_job_in_order(self):
        a = _task_meta(dataset_name="a", num_features=7, splits=[_split_meta(repeat=0, fold=f) for f in range(2)])
        b = _task_meta(dataset_name="b", splits=[_split_meta(fold=0)])
        c = TaskMetadataCollection([a, b])
        # Out-of-order, with a split shared by two jobs -> one TabArenaTaskMetadata per job, aligned.
        jobs = [self._job("e1", "b", 0, 0), self._job("e1", "a", 1, 0), self._job("e2", "a", 1, 0)]
        metas = c.metadata_for_jobs(jobs)

        triples = []
        for m in metas:
            assert len(m.splits_metadata) == 1  # unrolled to exactly the job's split
            (split,) = m.splits_metadata.values()
            triples.append((m.tabarena_task_name, split.fold, split.repeat))
        assert triples == [("b", 0, 0), ("a", 1, 0), ("a", 1, 0)]
        # dataset-level fields are on the same typed object
        assert metas[1].num_features == 7

    def test_metadata_for_jobs_unknown_split_raises(self):
        c = TaskMetadataCollection([_task_meta(dataset_name="a", splits=[_split_meta(fold=0)])])
        with pytest.raises(ValueError, match="not splits of this collection"):
            c.metadata_for_jobs([self._job("e1", "a", 0, 0), self._job("e1", "a", 9, 0)])


def _make_user_task(cache_dir: Path, *, name: str = "custom_ds", n: int = 12) -> UserTask:
    """A real, persisted classification ``UserTask`` (no model fitting) for the tests below."""
    dataset = pd.DataFrame(
        {
            "num": np.arange(n, dtype="int64"),
            "cat": pd.Series(["A", "B"] * (n // 2), dtype="category"),
            "target": pd.Series(["neg", "pos"] * (n // 2), dtype="category"),
        },
    )
    splits = {0: {0: (list(range(n - 2)), [n - 2, n - 1])}}
    task = UserTask(task_name=name, task_cache_path=cache_dir)
    task.save_task(
        task.create_task(dataset=dataset, target_feature="target", problem_type="classification", splits=splits),
    )
    return task


class TestFromUserTasks:
    def test_single_task_matches_loaded_metadata(self, tmp_path):
        # `from_user_tasks` loads the task's own metadata, so it equals building from that metadata.
        task = _make_user_task(tmp_path)
        c = TaskMetadataCollection.from_user_tasks(task)
        assert c == TaskMetadataCollection.from_source([task.load().metadata])
        # The task's portable id is carried through, so the collection is runnable without a
        # separate `user_tasks=` override (the runner resolves it from this `task_id_str`).
        assert c.dataset_to_tid() == {task.tabarena_task_name: task.task_id}

    def test_accepts_single_or_iterable(self, tmp_path):
        a = _make_user_task(tmp_path / "a", name="ds_a")
        b = _make_user_task(tmp_path / "b", name="ds_b")
        assert TaskMetadataCollection.from_user_tasks(a).dataset_names() == [a.tabarena_task_name]
        assert TaskMetadataCollection.from_user_tasks([a, b]).dataset_names() == [
            a.tabarena_task_name,
            b.tabarena_task_name,
        ]


class TestPreset:
    def test_directly_built_collection_has_no_preset(self):
        c = TaskMetadataCollection.from_source([_task_meta(dataset_name="ds_a")])
        assert c.preset is None
        assert c.subset([("ds_a", 0, 0)]).preset is None

    def test_from_preset_records_the_suite_and_subsets_keep_it(self):
        c = TaskMetadataCollection.from_preset("TabArena-v0.1")
        assert c.preset == "TabArena-v0.1"
        assert c.subset_tasks(problem_types=["binary"]).preset == "TabArena-v0.1"

    def test_with_preset_binds_the_suite_source_and_keeps_the_tasks(self):
        from tabarena.legacy.benchmark.task.metadata.sources import TabArenaV0pt1TaskMetadataSource

        plain = TaskMetadataCollection.from_source([_task_meta(dataset_name="ds_a")])
        bound = plain.with_preset("TabArena-v0.1")
        assert bound.preset == "TabArena-v0.1"
        assert isinstance(bound.source, TabArenaV0pt1TaskMetadataSource)
        assert bound == plain  # same tasks; only the provenance changed
        assert bound.subset([("ds_a", 0, 0)]).preset == "TabArena-v0.1"
        assert plain.preset is None  # the original is untouched

    def test_with_preset_unknown_suite_raises(self):
        plain = TaskMetadataCollection.from_source([_task_meta(dataset_name="ds_a")])
        with pytest.raises(ValueError, match="Unknown preset"):
            plain.with_preset("NoSuchArena")
