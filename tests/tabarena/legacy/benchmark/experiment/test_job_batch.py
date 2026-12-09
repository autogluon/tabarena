"""Tests for the Job serialization surface: Job.to_dict/from_dict, build_jobs,
filter_jobs_by_constraints, job_cache_exists, and the JobBatch directory artifact.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from tabarena.legacy.benchmark.experiment import (
    ExperimentBatchRunner,
    Job,
    JobBatch,
    ModelConstraints,
    ValidationExpectation,
    ValidationProtocol,
    build_jobs,
    filter_jobs_by_constraints,
    job_cache_exists,
    job_cache_status,
    job_cache_status_batch,
    task_cache_key_from_task_id_str,
)
from tabarena.legacy.benchmark.task.metadata import TaskMetadataCollection
from tabarena.legacy.benchmark.validation_protocol import TABARENA_V0PT1_VALIDATION_PROTOCOL
from tabarena.utils.cache import CacheFunctionPickle

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_experiment(name: str = "lgbm_test", *, hp: dict | None = None, constraints: ModelConstraints | None = None):
    from autogluon.tabular.models import LGBModel

    from tabarena.legacy.benchmark.experiment import AGModelBagExperiment, ValidationProtocol

    return AGModelBagExperiment(
        name=name,
        model_cls=LGBModel,
        model_hyperparameters=hp or {},
        validation_protocol=ValidationProtocol.custom(num_bag_folds=2),
        time_limit=60,
        model_constraints=constraints,
    )


def _collection(tids, datasets, *, n_folds=1, n_samples=100, n_features=5) -> TaskMetadataCollection:
    """A small native collection built through the legacy bridge (carries shapes)."""

    def _col(value):
        return value if isinstance(value, list) else [value] * len(tids)

    df = pd.DataFrame(
        {
            "tid": tids,
            "dataset": datasets,
            "name": datasets,
            "problem_type": _col("binary"),
            "n_folds": _col(n_folds),
            "n_repeats": _col(1),
            "n_features": _col(n_features),
            "n_classes": _col(2),
            "NumberOfInstances": _col(200),
            "n_samples_train_per_fold": [float(x) for x in _col(n_samples)],
            "n_samples_test_per_fold": _col(50.0),
        },
    )
    return TaskMetadataCollection.from_legacy_df(df)


# ---------------------------------------------------------------------------
# Job.to_dict / from_dict (inline single-job form)
# ---------------------------------------------------------------------------


class TestJobDictRoundTrip:
    def test_round_trip(self):
        job = Job.create(_make_experiment("exp_a"), "ds_a", fold=1, repeat=2)
        restored = Job.from_dict(job.to_dict())
        assert restored.task == job.task
        assert restored.experiment.name == "exp_a"
        assert restored.experiment.to_yaml_str() == job.experiment.to_yaml_str()

    def test_dict_is_self_contained(self):
        data = Job.create(_make_experiment("exp_a"), "ds_a", fold=0).to_dict()
        assert data["experiment"]["name"] == "exp_a"  # experiment inlined, not referenced
        assert (data["dataset"], data["fold"], data["repeat"]) == ("ds_a", 0, 0)


# ---------------------------------------------------------------------------
# build_jobs — the shared grid enumerator
# ---------------------------------------------------------------------------


class TestBuildJobs:
    def test_expands_experiments_x_splits_in_task_split_experiment_order(self):
        collection = _collection([1, 2], ["ds_a", "ds_b"], n_folds=[2, 1])
        exp_a, exp_b = _make_experiment("exp_a"), _make_experiment("exp_b")
        jobs = build_jobs([exp_a, exp_b], collection)
        assert [(j.experiment.name, *j.task.as_triple()) for j in jobs] == [
            ("exp_a", "ds_a", 0, 0),
            ("exp_b", "ds_a", 0, 0),
            ("exp_a", "ds_a", 1, 0),
            ("exp_b", "ds_a", 1, 0),
            ("exp_a", "ds_b", 0, 0),
            ("exp_b", "ds_b", 0, 0),
        ]

    def test_sparse_collection_respected(self):
        collection = _collection([1, 2], ["ds_a", "ds_b"], n_folds=3).subset(
            [("ds_a", 0, 0), ("ds_b", 2, 0)],
        )
        jobs = build_jobs([_make_experiment()], collection)
        assert [j.task.as_triple() for j in jobs] == [("ds_a", 0, 0), ("ds_b", 2, 0)]


# ---------------------------------------------------------------------------
# filter_jobs_by_constraints
# ---------------------------------------------------------------------------


class TestExperimentAttachedConstraints:
    def test_build_jobs_drops_incompatible_pairs(self):
        collection = _collection([1, 2], ["small", "big"], n_samples=[100, 100_000])
        constrained = _make_experiment(
            "constrained",
            constraints=ModelConstraints(max_n_samples_train_per_fold=10_000),
        )
        unconstrained = _make_experiment("unconstrained")
        jobs = build_jobs([constrained, unconstrained], collection)
        # The constrained experiment loses "big"; the unconstrained one keeps everything.
        assert [(j.experiment.name, j.task.dataset) for j in jobs] == [
            ("constrained", "small"),
            ("unconstrained", "small"),
            ("unconstrained", "big"),
        ]

    def test_filter_requires_split_lookup_only_for_constrained_jobs(self):
        collection = _collection([1], ["ds_a"])
        # An unconstrained job on a split outside the collection passes through untouched...
        unconstrained_job = Job.create(_make_experiment("unconstrained"), "ds_a", fold=7)
        assert filter_jobs_by_constraints([unconstrained_job], task_metadata=collection) == [unconstrained_job]
        # ...but a constrained one needs its shape and raises.
        constrained_job = Job.create(
            _make_experiment("constrained", constraints=ModelConstraints(max_n_features=5)),
            "ds_a",
            fold=7,
        )
        with pytest.raises(ValueError, match="not a split"):
            filter_jobs_by_constraints([constrained_job], task_metadata=collection)

    def test_run_jobs_respects_attached_constraints_without_running(self, tmp_path):
        """When constraints filter out every job, run_jobs returns [] without any task load."""
        collection = _collection([1], ["big"], n_samples=100_000)
        runner = ExperimentBatchRunner(expname=str(tmp_path), task_metadata=collection)
        experiment = _make_experiment(constraints=ModelConstraints(max_n_samples_train_per_fold=10))
        results = runner.run_jobs([Job.create(experiment, "big", fold=0)])
        assert results == []

    def test_constraints_round_trip_through_job_batch(self, tmp_path):
        collection = _collection([1], ["small"], n_samples=100)
        constraints = ModelConstraints(max_n_samples_train_per_fold=10_000, regression_support=False)
        experiment = _make_experiment("constrained", constraints=constraints)
        batch = JobBatch(jobs=[Job.create(experiment, "small", fold=0)], task_metadata=collection)
        batch.save(tmp_path / "batch")
        loaded = JobBatch.load(tmp_path / "batch")
        # The shipped sweep carries the constraints with the experiment itself.
        assert loaded.experiments[0].model_constraints == constraints


# ---------------------------------------------------------------------------
# job_cache_exists — writer-aligned cache-hit check
# ---------------------------------------------------------------------------


class TestJobCacheExists:
    def test_task_cache_key_normalization(self):
        assert task_cache_key_from_task_id_str("363612") == 363612
        user_key = task_cache_key_from_task_id_str("UserTask|9900335484|ds/uuid")
        assert isinstance(user_key, str)  # UserTask slug, not an int

    def test_miss_then_hit(self, tmp_path):
        kwargs = {
            "output_dir": str(tmp_path),
            "method_name": "exp_a",
            "task_id_str": "42",
            "fold": 1,
            "repeat": 0,
        }
        assert not job_cache_exists(**kwargs)
        # Write through the same layout the engine writes: data/{method}/{task}/{repeat}_{fold}.
        cacher = CacheFunctionPickle(cache_name="results", cache_path=str(tmp_path / "data" / "exp_a" / "42" / "0_1"))
        cacher.save_cache({"metric_error": 0.1})
        assert job_cache_exists(**kwargs)
        # A different coordinate still misses.
        assert not job_cache_exists(**{**kwargs, "fold": 0})

    def test_status_tracks_the_recorded_protocol(self, tmp_path):
        kwargs = {
            "output_dir": str(tmp_path),
            "method_name": "exp_a",
            "task_id_str": "42",
            "fold": 1,
            "repeat": 0,
        }
        assert job_cache_status(**kwargs, expected_key="8x1") == "missing"
        cacher = CacheFunctionPickle(cache_name="results", cache_path=str(tmp_path / "data" / "exp_a" / "42" / "0_1"))
        cacher.save_cache({"metric_error": 0.1})
        # A result without a side record predates protocol recording and is trusted as is.
        assert job_cache_status(**kwargs, expected_key="8x1") == "legacy"
        cacher.save_aux("validation_protocol", {"key": "8x1", "flavour": "bagged"})
        assert job_cache_status(**kwargs, expected_key="8x1") == "hit"
        assert job_cache_status(**kwargs, expected_key="3x1") == "mismatch"
        assert job_cache_status_batch(
            items=[("exp_a", "42", 1, 0, "8x1"), ("exp_a", "42", 1, 0, "3x1"), ("exp_a", "42", 0, 0, "8x1")],
            output_dir=str(tmp_path),
        ) == ["hit", "mismatch", "missing"]


# ---------------------------------------------------------------------------
# JobBatch — validation + directory round trip
# ---------------------------------------------------------------------------


class TestJobBatch:
    def _batch(self) -> JobBatch:
        collection = _collection([1, 2], ["ds_a", "ds_b"], n_folds=[2, 1])
        exp_a, exp_b = _make_experiment("exp_a"), _make_experiment("exp_b", hp={"learning_rate": 0.05})
        # Non-rectangular on purpose: exp_b only runs on ds_a fold 0.
        jobs = [
            Job.create(exp_a, "ds_a", fold=0),
            Job.create(exp_a, "ds_a", fold=1),
            Job.create(exp_a, "ds_b", fold=0),
            Job.create(exp_b, "ds_a", fold=0),
        ]
        return JobBatch(jobs=jobs, task_metadata=collection)

    def test_name_collision_between_different_experiments_raises(self):
        collection = _collection([1], ["ds_a"])
        jobs = [
            Job.create(_make_experiment("same"), "ds_a", fold=0),
            Job.create(_make_experiment("same", hp={"learning_rate": 0.05}), "ds_a", fold=0),
        ]
        with pytest.raises(ValueError, match="share the name"):
            JobBatch(jobs=jobs, task_metadata=collection)

    def test_job_split_not_in_collection_raises(self):
        collection = _collection([1], ["ds_a"], n_folds=1)
        with pytest.raises(ValueError, match="not in `task_metadata`"):
            JobBatch(jobs=[Job.create(_make_experiment(), "ds_a", fold=5)], task_metadata=collection)

    def test_experiments_deduplicated_in_first_seen_order(self):
        batch = self._batch()
        assert [e.name for e in batch.experiments] == ["exp_a", "exp_b"]

    def test_save_load_round_trip(self, tmp_path):
        batch = self._batch()
        batch.save(tmp_path / "batch")
        loaded = JobBatch.load(tmp_path / "batch")

        assert [(j.experiment.name, *j.task.as_triple()) for j in loaded.jobs] == [
            (j.experiment.name, *j.task.as_triple()) for j in batch.jobs
        ]
        # Compare the parsed dict form (YAML key order is not part of the identity).
        assert [e.to_yaml_dict() for e in loaded.experiments] == [e.to_yaml_dict() for e in batch.experiments]
        assert loaded.task_metadata.dataset_fold_repeats() == batch.task_metadata.dataset_fold_repeats()
        # Shared experiments stay shared after load (stored once, referenced by name).
        exp_a_jobs = [j for j in loaded.jobs if j.experiment.name == "exp_a"]
        assert all(j.experiment is exp_a_jobs[0].experiment for j in exp_a_jobs)

    def test_cache_config_round_trip(self, tmp_path):
        from tabarena.caching import CacheConfig

        cfg = CacheConfig(openml="/o", huggingface="/hf", tabarena="/t", scope_openml=True)
        batch = JobBatch(jobs=self._batch().jobs, task_metadata=self._batch().task_metadata, cache_config=cfg)
        loaded = JobBatch.load(batch.save(tmp_path / "batch"))
        assert loaded.cache_config == cfg  # str-valued config round-trips equal

    def test_no_cache_config_loads_as_none(self, tmp_path):
        loaded = JobBatch.load(self._batch().save(tmp_path / "batch"))
        assert loaded.cache_config is None

    def test_validation_expectation_round_trip(self, tmp_path):
        expectation = ValidationExpectation(
            protocol=TABARENA_V0PT1_VALIDATION_PROTOCOL.with_origin(arena="TabArena", enforced=True),
            enforced=True,
            arena="TabArena",
        )
        base = self._batch()
        batch = JobBatch(jobs=base.jobs, task_metadata=base.task_metadata, validation_expectation=expectation)
        path = batch.save(tmp_path / "batch")
        assert (path / "validation_protocol.json").exists()
        loaded = JobBatch.load(path)
        assert loaded.validation_expectation == expectation
        assert loaded.validation_expectation.protocol.enforced is True

    def test_no_expectation_loads_as_none_and_removes_a_stale_file(self, tmp_path):
        base = self._batch()
        expectation = ValidationExpectation(
            protocol=ValidationProtocol.custom(num_bag_folds=3), enforced=False, arena="Arena"
        )
        path = JobBatch(jobs=base.jobs, task_metadata=base.task_metadata, validation_expectation=expectation).save(
            tmp_path / "batch"
        )
        assert (path / "validation_protocol.json").exists()
        # Re-saving the same directory without an expectation must not leave the old record behind.
        JobBatch(jobs=base.jobs, task_metadata=base.task_metadata).save(path)
        assert not (path / "validation_protocol.json").exists()
        assert JobBatch.load(path).validation_expectation is None

    def test_task_source_round_trip(self, tmp_path, monkeypatch):
        import tabarena.legacy.benchmark.task.data_foundry as df_pkg
        from tabarena.legacy.benchmark.task.metadata.sources import DataFoundryTaskMetadataSource

        class _DummyCollection:
            name = "BeyondArena"

        # The BeyondArena source builds its collection lazily; keep the optional data-foundry import out.
        monkeypatch.setattr(df_pkg, "get_beyond_arena_collection", _DummyCollection)
        base = self._batch()
        collection = base.task_metadata.with_preset("BeyondArena")
        path = JobBatch(jobs=base.jobs, task_metadata=collection).save(tmp_path / "batch")
        with (path / "task_source.json").open() as f:
            assert json.load(f) == {"preset": "BeyondArena"}

        loaded = JobBatch.load(path)
        assert loaded.task_metadata.preset == "BeyondArena"
        assert isinstance(loaded.task_metadata.source, DataFoundryTaskMetadataSource)
        # The tasks themselves are the shipped ones, only their provenance was rebound.
        assert loaded.task_metadata.dataset_fold_repeats() == base.task_metadata.dataset_fold_repeats()

    def test_no_task_source_loads_without_preset_and_removes_a_stale_file(self, tmp_path, monkeypatch):
        import tabarena.legacy.benchmark.task.data_foundry as df_pkg

        monkeypatch.setattr(df_pkg, "get_beyond_arena_collection", type("_DummyCollection", (), {"name": "X"}))
        base = self._batch()
        path = JobBatch(jobs=base.jobs, task_metadata=base.task_metadata.with_preset("BeyondArena")).save(
            tmp_path / "batch"
        )
        assert (path / "task_source.json").exists()
        # Re-saving the same directory from a preset-less collection must not leave the old record behind.
        JobBatch(jobs=base.jobs, task_metadata=base.task_metadata).save(path)
        assert not (path / "task_source.json").exists()
        assert JobBatch.load(path).task_metadata.preset is None

    def test_load_with_unknown_experiment_reference_raises(self, tmp_path):
        batch = self._batch()
        path = batch.save(tmp_path / "batch")
        jobs_file = path / "jobs.json"
        jobs_file.write_text(jobs_file.read_text().replace("exp_b", "exp_missing"))
        with pytest.raises(ValueError, match="exp_missing"):
            JobBatch.load(path)
