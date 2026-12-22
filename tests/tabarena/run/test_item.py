from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from data_foundry.task import Predictions

import tabarena.run.item as item_module
from tabarena.method import MethodEntry, explain_item, register_method, settings_of
from tabarena.method.weights import HubWeights
from tabarena.pipeline import (
    DEFAULT_FEATURES,
    SAMPLE_BOUND,
    SYSTEM_PIPELINE,
    FeatureCache,
    FeatureStep,
    FeatureSteps,
    Holdout,
    RowEncoder,
    StratifiedSubsample,
    ValueBounds,
    build_split_entries,
    element,
    held_scorer,
    hold_to_range,
    pooled_oof,
    ref_of,
)
from tabarena.run import (
    Budget,
    RunEnv,
    RunRecord,
    SampledTest,
    Seeds,
    WorkBatch,
    ag_pooled,
    build_features,
    features_lacking,
    fetch_encoder_weights,
    item_status,
    labels_hash,
    mirror_lacks,
    prepare,
    read_arrays,
    read_heartbeat,
    read_record,
    record_failure,
    recorder as recorder_module,
    rows_hash,
    run_item,
)
from tabarena.run.machine import ENV_FEATURES_MODE

from .helpers import (
    TOY_WEIGHTS,
    WILD,
    ToySystem,
    WeightsToy,
    register_toy,
    shipped_as_log,
    toy_env,
    toy_frame,
    toy_item,
    toy_task,
)


@pytest.fixture(autouse=True)
def _toy():
    register_toy()
    ToySystem.calls.clear()
    ToySystem.warmed_for.clear()


@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_an_item_runs_and_its_record_states_what_happened(tmp_path, problem):
    task = toy_task(tmp_path, problem=problem, n=900)
    item, env = toy_item(task, fold=1), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok" and record.failure is None
    folder = env.item_dir(item.method, item.key)
    assert read_record(folder) == record
    assert RunRecord.model_validate_json((folder / "record.json").read_text()) == record

    split = task.split(0, 1)
    train = split.train()
    assert record.item.model_dump() == {
        "method": "ToySystem", "method_version": "", "config": 0, "dataset": "toy", "fit_key": task.fit_key,
        "repeat": 0, "fold": 1, "seed_replicate": 0, "attempt": 0, "study": "", "fallback": 0,
    }  # fmt: skip
    assert record.seeds == Seeds.derive(task.seed, 0, 1, 0)
    assert record.pipeline == ToySystem.settings.pipeline.refs()
    data = record.data
    assert (data.n_fit_rows, data.n_test_rows, data.n_features_in) == (600, 300, 3)
    assert data.fit_rows_hash == rows_hash(train.X.index) == data.val_rows_hash
    assert data.train_labels_hash == labels_hash(train.y)
    assert data.test_labels_hash == labels_hash(split.test_scorer().rows["y"])
    assert (data.val_kind, data.oof_coverage, data.rows_dropped, data.uuid) == ("kfold", 1.0, 0, task.spec.uuid)
    assert record.method.n_children == 4 and record.method.child_seeds[0] == record.seeds.model
    assert record.method_reported == {"api_version": "toy-1"}
    assert record.versions.tabarena and record.versions.data_foundry

    arrays = read_arrays(folder)
    assert arrays.pred_test.index.equals(pd.Index(split.positions("test")))
    assert arrays.pred_final is None  # the stored parameters give it back from the raw output
    assert len(arrays.children) == 4
    np.testing.assert_array_equal(
        np.mean([c.values for c in arrays.children], axis=0).astype(np.float32), arrays.pred_test.values
    )
    assert arrays.validation.kind == "kfold" and arrays.fit_rows.equals(train.X.index)
    assert record.predictions.derived == {"pooled": "ag_pooled"}
    assert set(record.predictions.files) == {"test.parquet", "fit.parquet", "children.parquet"}

    scores = split.score(arrays.pred_test)
    assert record.scores.test_error_raw == pytest.approx(scores.test_error)
    assert record.scores.score_fp == task.spec.fingerprints.score
    pooled = pooled_oof(arrays.validation)
    assert record.scores.val_error == pytest.approx(train.scorer.on(np.asarray(pooled.index))(pooled))
    timing = record.timing
    assert timing.fit_s >= timing.parts["model"] > 0 and timing.predict_s > 0
    assert {"warmup", "sampler", "read", "features", "post", "prepare_predict", "save"} <= set(timing.parts)
    assert record.resources.cpus >= 1 and record.resources.peak_memory_gb > 0
    assert record.resources.memory_estimate_gb is None and record.resources.gpu_memory_estimate_gb is None
    assert item_status(item, env.out) == "done"
    assert not list((tmp_path / "scratch").iterdir())


def test_the_record_holds_the_memory_a_method_estimated_for_its_fit(tmp_path):
    register_method(MethodEntry(name="ToyEstimating", cls=ToySystem, configs=({"estimate_gb": 1.5},)), replace=True)
    record = run_item(toy_item(toy_task(tmp_path), method="ToyEstimating"), env=toy_env(tmp_path))
    assert record.status == "ok"
    assert record.resources.memory_estimate_gb == 1.5
    assert record.resources.gpu_memory_estimate_gb is None


def test_a_record_states_the_study_of_its_item(tmp_path):
    task, env = toy_task(tmp_path), toy_env(tmp_path)
    item = toy_item(task, seed_replicate=1, study_name="seeds")
    assert run_item(item, env=env).item.study == "seeds"
    lost = dataclasses.replace(item, attempt=1)
    record_failure(lost, "preempted", -15, "the node went away", store=env.out)
    assert read_record(env.item_dir(lost.method, lost.key)).item.study == "seeds"
    with pytest.raises(ValueError, match="cannot name a study"):
        toy_item(task, study_name="../other")


class SpySplit:
    """A split that logs every call."""

    def __init__(self, split, calls):
        self._split, self._calls = split, calls

    def __getattr__(self, name):
        value = getattr(self._split, name)
        if not callable(value):
            return value

        def logged(*args, **kwargs):
            self._calls.append(name)
            return value(*args, **kwargs)

        return logged


def test_access_order(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    calls: list[str] = ToySystem.calls
    real = item_module.open_split

    def spied(item, env=None):
        opened, split = real(item, env)
        return opened, SpySplit(split, calls)

    monkeypatch.setattr(item_module, "open_split", spied)
    assert run_item(toy_item(task), env=toy_env(tmp_path)).status == "ok"
    assert calls == ["warmup", "train_index", "train", "fit", "test", "score"]
    assert ToySystem.warmed_for == [task.info.problem_type]  # the warm-up is told which kind of task follows


def test_the_memory_arrow_freed_is_released_after_each_read(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    calls: list[str] = ToySystem.calls
    real = item_module.open_split

    def spied(item, env=None):
        opened, split = real(item, env)
        return opened, SpySplit(split, calls)

    monkeypatch.setattr(item_module, "open_split", spied)
    monkeypatch.setattr(item_module, "release_read_memory", lambda: calls.append("release"))
    assert run_item(toy_item(task), env=toy_env(tmp_path)).status == "ok"
    assert calls == ["warmup", "train_index", "train", "release", "fit", "test", "release", "score"]


def test_a_method_that_raises_leaves_a_failure_record(tmp_path):
    task = toy_task(tmp_path)
    item, env = toy_item(task, config=2), toy_env(tmp_path)
    record = run_item(item, env=env)
    failure = record.failure
    assert record.status == "failed" and record.scores is None
    assert (failure.exit_cause, failure.stage) == ("exception", "model")
    assert failure.exception["type"] == "builtins.RuntimeError" and "told to fail" in failure.exception["message"]
    assert failure.exception["raised_by"] == "method" and failure.exception["frame"] == "helpers.py:fit"
    assert failure.data_shape == {"rows": 160, "features": 3, "classes": 2, "cells": 480}
    assert failure.budget_use["budget"]["fit_s"] == 60.0 and len(failure.signature) == 12
    assert read_record(env.item_dir(item.method, item.key)) == record
    assert item_status(item, env.out) == "failed"
    again = run_item(dataclasses.replace(item, attempt=1), env=env)
    assert again.failure.signature == failure.signature
    with pytest.raises(RuntimeError, match="told to fail"):
        run_item(dataclasses.replace(item, attempt=2), env=env, on_error="raise")
    assert item_status(dataclasses.replace(item, attempt=2), env.out) == "failed"


def test_a_fit_past_its_deadline_is_a_time_out(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    monkeypatch.setattr("tabarena.run.budget.GRACE_S", 0.0)
    monkeypatch.setattr(recorder_module, "deadline", lambda limit: None if limit is None else 1.1 * limit)
    env = toy_env(tmp_path)
    slow = toy_item(task, config=3, budget=Budget(fit_s=0.05, predict_s=60.0))
    record = run_item(slow, env=env)
    assert record.status == "failed"
    assert (record.failure.exit_cause, record.failure.stage) == ("hard_kill_timeout", "fit")
    assert record.failure.budget_use["charged"]["fit"] > 0.05
    in_time = run_item(toy_item(task, config=3, fold=1, budget=Budget(fit_s=30.0, predict_s=60.0)), env=env)
    assert in_time.status == "ok"
    predict = run_item(toy_item(task, fold=2, budget=Budget(fit_s=30.0, predict_s=1e-6)), env=env)
    assert (predict.failure.exit_cause, predict.failure.stage) == ("predict_timeout", "predict")


@element("test_slow_double", version=1)
@dataclass(frozen=True)
class _SlowDouble(FeatureStep):
    """Doubles column ``a``. Its fit sleeps, so its cache entry stores seconds that reading it does not take."""

    scope: ClassVar = "split"
    cached: ClassVar = True

    def consumes(self, info):
        return ["a"]

    def fit(self, X, info, y=None):
        time.sleep(0.4)

    def transform(self, X, state=None):
        return X * 2


class _CachedToy(ToySystem):
    settings: ClassVar = dataclasses.replace(
        ToySystem.settings,
        name="CachedToy",
        pipeline=dataclasses.replace(SYSTEM_PIPELINE, features=FeatureSteps((("slow", _SlowDouble()),))),
    )


def _cached_toy(tmp_path, folds=(0,)):
    """A task, and a feature cache folder that holds the slow step of ``CachedToy`` for some of its splits."""
    register_method(MethodEntry(name="CachedToy", cls=_CachedToy, configs=({},)), replace=True)
    task, hub = toy_task(tmp_path, n=600), tmp_path / "hub"
    for fold in folds:
        split = task.split(0, fold)
        cache = FeatureCache(None, hub).bound(
            dataset=task.name, data_fp=task.spec.fingerprints.data, fit_key=task.fit_key, repeat=0, fold=fold
        )
        assert len(build_split_entries(_CachedToy.settings.pipeline.features, cache, split.train(), split.test())) == 1
    return task, hub


def _slow_lookup(monkeypatch, seconds: float) -> None:
    lookup = FeatureCache.lookup

    def slow(self, *args, **kwargs):
        time.sleep(seconds)
        return lookup(self, *args, **kwargs)

    monkeypatch.setattr(FeatureCache, "lookup", slow)


def test_a_cache_hit_counts_its_stored_seconds_and_not_the_seconds_of_its_read(tmp_path, monkeypatch):
    task, hub = _cached_toy(tmp_path)
    item = toy_item(task, method="CachedToy")
    computed_env = RunEnv(out=tmp_path / "computed", scratch=tmp_path / "scratch")
    computed = run_item(item, env=computed_env)
    assert computed.status == "ok", computed.failure
    assert computed.timing.feature_cache == {"slow": "off"} and computed.timing.cached_fit_s == 0.0
    assert computed.timing.fit_s == pytest.approx(computed.timing.parts["fit"]) and computed.timing.fit_s >= 0.4

    _slow_lookup(monkeypatch, 0.3)
    env = RunEnv(out=tmp_path / "cached", scratch=tmp_path / "scratch", feature_cache=str(hub))
    beats, fit = [], ToySystem.fit

    def spy(self, train, *, ctx):
        beats.append(read_heartbeat(env.item_dir(item.method, item.key)))
        return fit(self, train, ctx=ctx)

    monkeypatch.setattr(_CachedToy, "fit", spy)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure
    timing = record.timing
    assert timing.feature_cache == {"slow": "hit"}
    assert timing.parts["feature_cache_read"] >= 0.3 and timing.parts["feature_cache_read_test"] > 0
    assert timing.fit_s == pytest.approx(timing.parts["fit"] - timing.parts["feature_cache_read"])
    assert timing.predict_s == pytest.approx(timing.parts["predict"] - timing.parts["feature_cache_read_test"])
    assert timing.cached_fit_s >= 0.4 and timing.cached_predict_s > 0
    # the heartbeat, which the launcher's deadline reads, counts the open fit phase as the clock does
    (open_fit,) = [phase for phase in beats[0]["open"] if phase["phase"] == "fit"]
    assert open_fit["elapsed_s"] >= 0.4
    assert open_fit["elapsed_s"] == pytest.approx(beats[0]["charged"]["fit"], abs=0.05)
    folders = [e.item_dir(item.method, item.key) for e in (computed_env, env)]
    np.testing.assert_array_equal(*(read_arrays(folder).pred_test.values for folder in folders))


def test_the_deadline_of_a_clock_counts_a_cache_hit_as_the_clock_does(tmp_path, monkeypatch):
    task, hub = _cached_toy(tmp_path, folds=(0, 1))
    monkeypatch.setattr("tabarena.run.budget.GRACE_S", 0.0)
    monkeypatch.setattr(recorder_module, "deadline", lambda limit: None if limit is None else 1.1 * limit)
    env = RunEnv(out=tmp_path / "cached", scratch=tmp_path / "scratch", feature_cache=str(hub))
    # the stored 0.4 seconds of the step are past the deadline, though reading them takes milliseconds
    short = run_item(toy_item(task, method="CachedToy", budget=Budget(fit_s=0.3, predict_s=60.0)), env=env)
    assert (short.failure.exit_cause, short.failure.stage) == ("hard_kill_timeout", "fit")
    assert short.failure.budget_use["charged"]["fit"] >= 0.4
    # a cap on the feature steps counts the stored seconds too
    capped_env = RunEnv(out=tmp_path / "capped", scratch=tmp_path / "scratch", feature_cache=str(hub))
    cap = Budget(fit_s=60.0, predict_s=60.0, part_caps={"features": 0.3})
    capped = run_item(toy_item(task, method="CachedToy", budget=cap), env=capped_env)
    assert (capped.failure.exit_cause, capped.failure.stage) == ("hard_kill_timeout", "features")
    # a read that takes long is on no clock: the fit phase is past its deadline on the wall and in time on the clock
    _slow_lookup(monkeypatch, 1.5)
    budget = Budget(fit_s=1.2, predict_s=60.0)
    slow_read = run_item(toy_item(task, method="CachedToy", fold=1, budget=budget), env=env)
    assert slow_read.status == "ok", slow_read.failure
    timing = slow_read.timing
    assert timing.parts["fit"] > 1.1 * budget.fit_s > timing.fit_s + timing.cached_fit_s


def test_prepare_copies_the_feature_cache_entries_of_a_batch_into_the_mirror(tmp_path, monkeypatch):
    task, hub = _cached_toy(tmp_path, folds=(0, 1))
    batch = WorkBatch(items=(toy_item(task, method="CachedToy"),), release="none", lock_hash="", code_sha="")
    mirror, out = tmp_path / "mirror", tmp_path / "out"
    assert prepare(batch, mirror, env=RunEnv(out=out)) == []  # no cache behind the mirror
    assert prepare(batch, mirror, env=RunEnv(out=out, feature_cache=str(hub), feature_cache_mode="off")) == []
    fetched = prepare(batch, mirror, env=RunEnv(out=out, feature_cache=str(hub)))
    assert sorted(path.rsplit("/", 1)[1].split("-")[0] for path in fetched) == ["r0_f0", "step.json"]  # not fold 1
    assert all((mirror / "features" / path).is_file() for path in fetched)
    assert prepare(batch, mirror, env=RunEnv(out=out, feature_cache=str(hub))) == []  # nothing is fetched twice
    # an item that reads the mirror and nothing behind it finds the entry
    alone = RunEnv(out=tmp_path / "results", mirror=mirror, scratch=tmp_path / "scratch")
    record = run_item(batch.items[0], env=alone)
    assert record.status == "ok", record.failure
    assert record.timing.feature_cache == {"slow": "hit"}
    # a run that requires its cached steps: the split with an entry runs, the one without fails and says why
    monkeypatch.setenv(ENV_FEATURES_MODE, "require")
    strict = RunEnv(out=tmp_path / "strict", mirror=mirror, scratch=tmp_path / "scratch")
    assert strict.feature_cache_mode == "require" and RunEnv.from_environment().feature_cache_mode == "require"
    assert run_item(batch.items[0], env=strict).timing.feature_cache == {"slow": "hit"}
    missed = run_item(toy_item(task, method="CachedToy", fold=1), env=strict)
    assert missed.status == "failed" and missed.failure.exception["type"].endswith("LookupError")
    assert "No feature cache entry for" in missed.failure.exception["message"]
    assert "tabflow features" in missed.failure.exception["message"]
    monkeypatch.delenv(ENV_FEATURES_MODE)
    assert RunEnv(out=tmp_path / "strict").feature_cache_mode == "use"
    # a launch finds the missing entry before a machine does
    both = WorkBatch(
        items=(batch.items[0], toy_item(task, method="CachedToy", fold=1)), release="none", lock_hash="", code_sha=""
    )
    assert features_lacking(batch, mirror) == []
    assert features_lacking(both, mirror) == ["test_slow_double@1 for toy (1 split)"]
    assert features_lacking(both, mirror, datasets=["another"]) == []
    assert features_lacking(both, mirror, methods=["AnotherMethod"]) == []
    assert features_lacking(both, tmp_path / "nobody_built") == ["test_slow_double@1 for toy (2 splits)"]


def test_the_mode_of_the_feature_cache_is_one_of_three(tmp_path, monkeypatch):
    for mode in ("use", "require", "off"):
        assert RunEnv(out=tmp_path, feature_cache_mode=mode).feature_cache_mode == mode
    with pytest.raises(ValueError, match="one of use, require, off, not 'required'"):
        RunEnv(out=tmp_path, feature_cache_mode="required")
    monkeypatch.setenv(ENV_FEATURES_MODE, "strict")  # a typo in the environment is no silent `use`
    with pytest.raises(ValueError, match="TABARENA_FEATURE_CACHE_MODE"):
        RunEnv.from_environment()
    monkeypatch.setenv(ENV_FEATURES_MODE, "")  # a variable that is set to nothing names no mode
    assert RunEnv.from_environment().feature_cache_mode == "use"


@element("test_value_upper", version=1)
@dataclass(frozen=True)
class _ValueUpper(FeatureStep):
    """A cached step per value of column ``c``."""

    add: int = 1
    scope: ClassVar = "value"
    cached: ClassVar = True

    def consumes(self, info):
        return ["c"]

    def transform(self, X, state=None):
        return X + self.add


def _value_toy(name, steps):
    cls = type(
        name,
        (ToySystem,),
        {
            "settings": dataclasses.replace(
                ToySystem.settings, name=name, pipeline=dataclasses.replace(SYSTEM_PIPELINE, features=steps)
            )
        },
    )
    register_method(MethodEntry(name=name, cls=cls, configs=({},)), replace=True)


def test_a_launch_looks_for_a_value_step_only_where_it_has_an_entry(tmp_path):
    _value_toy(
        "ValueToy", FeatureSteps((("first", _ValueUpper(1)), ("second", _ValueUpper(2)), ("slow", _SlowDouble())))
    )
    _value_toy("SecondAlone", FeatureSteps((("second", _ValueUpper(2)),)))
    task, mirror = toy_task(tmp_path, n=120), tmp_path / "mirror"
    batch = WorkBatch(items=(toy_item(task, method="ValueToy"),), release="none", lock_hash="", code_sha="")
    # the second step reads a column the first one wrote: it has no entry anywhere, and is not asked for one
    assert features_lacking(batch, mirror) == [
        "test_slow_double@1 for toy (1 split)",
        "test_value_upper@1 for toy (1 split)",
    ]
    assert len(build_features(batch, mirror)) == 2
    assert features_lacking(batch, mirror) == []
    # the same step is the first on its columns in another method of the batch: there it has an entry, in any order
    alone = toy_item(task, method="SecondAlone")
    for items in ((batch.items[0], alone), (alone, batch.items[0])):
        both = WorkBatch(items=items, release="none", lock_hash="", code_sha="")
        assert features_lacking(both, mirror) == ["test_value_upper@1 for toy (1 split)"]
    assert len(build_features(both, mirror)) == 1
    assert features_lacking(both, mirror) == []
    record = run_item(batch.items[0], env=RunEnv(out=tmp_path / "out", mirror=mirror, feature_cache_mode="require"))
    assert record.status == "ok", record.failure
    # the step without an entry is computed, also by a run that requires its cached steps
    assert record.timing.feature_cache == {"first": "hit", "second": "miss", "slow": "hit"}


@element("test_take_c", version=1)
@dataclass(frozen=True)
class _TakeC(FeatureStep):
    """A step that replaces column ``c`` by a column of another name."""

    scope: ClassVar = "value"

    def consumes(self, info):
        return ["c"]

    def transform(self, X, state=None):
        return X.rename(columns={"c": "c_taken"})


@element("test_value_two", version=1)
@dataclass(frozen=True)
class _ValueTwo(FeatureStep):
    """A cached step per value of the columns ``c`` and ``a``."""

    scope: ClassVar = "value"
    cached: ClassVar = True

    def consumes(self, info):
        return ["c", "a"]

    def transform(self, X, state=None):
        return X + 1


@element("test_fold_c", version=1)
@dataclass(frozen=True)
class _FoldOnC(FeatureStep):
    """A step on column ``c`` that a method fits inside each inner fold."""

    scope: ClassVar = "fold"

    def consumes(self, info):
        return ["c"]

    def transform(self, X, state=None):
        return X


@element("test_split_c", version=1)
@dataclass(frozen=True)
class _SplitC(FeatureStep):
    """A cached step on column ``c`` that is fitted per split."""

    scope: ClassVar = "split"
    cached: ClassVar = True

    def consumes(self, info):
        return ["c"]

    def transform(self, X, state=None):
        return X * 2


@element("test_split_no_such", version=1)
@dataclass(frozen=True)
class _SplitNoSuch(_SplitC):
    """A cached split step that names a column no toy task has."""

    def consumes(self, info):
        return ["no_such_column"]


def test_the_launch_the_builder_and_the_run_agree_on_a_value_step_behind_another(tmp_path):
    """One of the two columns of the value step is taken away before it: no entry is built, asked for or read."""
    features = FeatureSteps((("take", _TakeC()), ("two", _ValueTwo())))
    _value_toy("BehindToy", features)
    task, mirror = toy_task(tmp_path, n=120), tmp_path / "mirror"
    assert features.dataset_cached(task.info) == set()
    batch = WorkBatch(items=(toy_item(task, method="BehindToy"),), release="none", lock_hash="", code_sha="")
    assert features_lacking(batch, mirror) == []
    assert build_features(batch, mirror) == []
    record = run_item(batch.items[0], env=RunEnv(out=tmp_path / "out", mirror=mirror, feature_cache_mode="require"))
    assert record.status == "ok", record.failure
    assert record.timing.feature_cache == {"take": "off", "two": "miss"}


def test_a_launch_looks_for_the_group_context_behind_the_type_step(tmp_path):
    """The type step reads the columns of the group context and leaves them: the later step has an entry to lack."""
    settings = dataclasses.replace(
        ToySystem.settings,
        name="DefaultSteps",
        pipeline=dataclasses.replace(SYSTEM_PIPELINE, features=DEFAULT_FEATURES),
    )
    cls = type("DefaultSteps", (ToySystem,), {"settings": settings})
    register_method(MethodEntry(name="DefaultSteps", cls=cls, configs=({},)), replace=True)
    frame = toy_frame(240)
    frame["g"] = np.arange(len(frame)) % 39  # whole groups per fold: the folds of the toy task take every third row
    task, mirror = toy_task(tmp_path, frame=frame, group="g", group_context="all_rows"), tmp_path / "mirror"
    columns, fresh = DEFAULT_FEATURES.first_reads(task.info)["group_context"]
    assert columns and not fresh, "the type step reads every column of the group context before it"
    batch = WorkBatch(items=(toy_item(task, method="DefaultSteps"),), release="none", lock_hash="", code_sha="")
    assert features_lacking(batch, mirror) == ["group_context@3 for toy (1 split)"]
    required = {"mirror": mirror, "feature_cache_mode": "require"}
    record = run_item(batch.items[0], env=RunEnv(out=tmp_path / "before", **required))
    assert record.status == "failed" and record.failure.stage == "features"
    assert "No feature cache entry for GroupContext" in record.failure.exception["message"]
    assert len(build_features(batch, mirror)) == 1
    assert features_lacking(batch, mirror) == []
    record = run_item(batch.items[0], env=RunEnv(out=tmp_path / "after", **required))
    assert record.status == "ok", record.failure
    assert record.timing.feature_cache["group_context"] == "hit"


def test_a_launch_asks_for_the_entry_of_the_rows_the_sampler_draws(tmp_path):
    """A sampler that draws within the container's rows reads its entry; one that draws its own rows needs its own."""
    settings = dataclasses.replace(
        ToySystem.settings,
        name="DefaultStepsRows",
        pipeline=dataclasses.replace(SYSTEM_PIPELINE, features=DEFAULT_FEATURES),
    )
    cls = type("DefaultStepsRows", (ToySystem,), {"settings": settings})
    register_method(MethodEntry(name="DefaultStepsRows", cls=cls, configs=({},)), replace=True)
    frame = toy_frame(240)
    frame["g"] = np.arange(len(frame)) % 39
    task, mirror = toy_task(tmp_path, frame=frame, group="g", group_context="all_rows"), tmp_path / "mirror"
    whole = toy_item(task, method="DefaultStepsRows")
    sampled = {"sampler": dataclasses.asdict(ref_of(StratifiedSubsample(max_rows=60)))}
    fewer = toy_item(task, method="DefaultStepsRows", study=sampled)
    batches = [WorkBatch(items=(item,), release="none", lock_hash="", code_sha="") for item in (whole, fewer)]
    assert len(build_features(batches[0], mirror)) == 1
    # a row cap draws within the rows of the container: the feature steps are fitted on those, as for every
    # method, and the entry built for them is the one the capped fit reads
    assert [features_lacking(batch, mirror) for batch in batches] == [[], []]
    assert build_features(batches[1], mirror) == [], "the capped fit has no entry of its own to build"
    required = {"mirror": mirror, "feature_cache_mode": "require"}
    record = run_item(fewer, env=RunEnv(out=tmp_path / "fewer", **required))
    assert record.status == "ok", record.failure
    assert record.timing.feature_cache["group_context"] == "hit"
    full = run_item(whole, env=RunEnv(out=tmp_path / "whole", **required))
    assert full.status == "ok" and full.timing.feature_cache["group_context"] == "hit", full.failure
    assert record.data.n_fit_rows <= 60 < full.data.n_fit_rows
    assert SAMPLE_BOUND in record.method.size_rules_fired
    # a sampler that draws rows of its own asks for their entry, and what the launch refuses fails on the machine;
    # a split hands a fit its rows in ascending position: rows in another order name the same entry
    backwards = toy_item(task, method="DefaultStepsRows", study={"sampler": dataclasses.asdict(ref_of(Backwards()))})
    batch = WorkBatch(items=(backwards,), release="none", lock_hash="", code_sha="")
    assert features_lacking(batch, mirror) == ["group_context@3 for toy (1 split, rows of test_sampler_backwards@1)"]
    record = run_item(backwards, env=RunEnv(out=tmp_path / "before", **required))
    assert record.status == "failed" and record.failure.stage == "features"
    assert len(build_features(batch, mirror)) == 1 and features_lacking(batch, mirror) == []
    record = run_item(backwards, env=RunEnv(out=tmp_path / "backwards", **required))
    assert record.status == "ok" and record.timing.feature_cache["group_context"] == "hit", record.failure
    # a size rule that leaves the task alone asks for the container's entry, and its line names no sampler
    rule = {"sampler": dataclasses.asdict(ref_of(StratifiedSubsample(max_rows=60, above_classes=10)))}
    alone = toy_item(task, method="DefaultStepsRows", study=rule)
    batch = WorkBatch(items=(alone,), release="none", lock_hash="", code_sha="")
    assert features_lacking(batch, mirror) == []
    assert features_lacking(batch, tmp_path / "nobody_built") == ["group_context@3 for toy (1 split)"]
    # a sampler that raises is named with its method and task
    failing = toy_item(task, method="DefaultStepsRows", study={"sampler": dataclasses.asdict(ref_of(FailingSampler()))})
    batch = WorkBatch(items=(failing,), release="none", lock_hash="", code_sha="")
    said = "The sampler test_sampler_that_fails@1 of DefaultStepsRows raised on toy .*RuntimeError: no rows today"
    with pytest.raises(item_module.SamplerDrawError, match=said):
        features_lacking(batch, mirror)


def test_a_split_step_whose_columns_are_all_taken_away_gets_a_note_from_the_build(tmp_path):
    """Only a run of the steps shows that the step is dead: the build notes it, and the launch reads the note."""
    _value_toy("DeadToy", FeatureSteps((("take", _TakeC()), ("split", _SplitC()))))
    task, mirror = toy_task(tmp_path, n=120), tmp_path / "mirror"
    batch = WorkBatch(items=(toy_item(task, method="DeadToy"),), release="none", lock_hash="", code_sha="")
    assert features_lacking(batch, mirror) == ["test_split_c@1 for toy (1 split)"]
    (note,) = build_features(batch, mirror)
    assert note.startswith("test_split_c@1-") and note.endswith(".unused")
    assert (mirror / "features" / note.split("/")[0] / "step.json").is_file()
    assert features_lacking(batch, mirror) == []
    assert build_features(batch, mirror) == [], "a note that is there is not written again"
    # the note is of these steps: where nothing takes the column away the step has an entry to lack
    _value_toy("AliveToy", FeatureSteps((("split", _SplitC()),)))
    alive = WorkBatch(items=(toy_item(task, method="AliveToy"),), release="none", lock_hash="", code_sha="")
    assert features_lacking(alive, mirror) == ["test_split_c@1 for toy (1 split)"]
    both = WorkBatch(items=(*batch.items, *alive.items), release="none", lock_hash="", code_sha="")
    assert features_lacking(both, mirror) == ["test_split_c@1 for toy (1 split)"]
    # and of this sampler: other rows can have what these lack
    drawn = {"sampler": dataclasses.asdict(ref_of(Backwards()))}
    other_rows = WorkBatch(
        items=(toy_item(task, method="DeadToy", study=drawn),), release="none", lock_hash="", code_sha=""
    )
    assert features_lacking(other_rows, mirror) == [
        "test_split_c@1 for toy (1 split, rows of test_sampler_backwards@1)"
    ]
    # a row cap draws within the rows of the container, which its feature steps are fitted on: the note is its too
    sampled = {"sampler": dataclasses.asdict(ref_of(StratifiedSubsample(max_rows=60)))}
    fewer = WorkBatch(
        items=(toy_item(task, method="DeadToy", study=sampled),), release="none", lock_hash="", code_sha=""
    )
    assert features_lacking(fewer, mirror) == []
    # and of this data seed: a sampler draws other rows for another one
    reseeded = WorkBatch(
        items=(dataclasses.replace(batch.items[0], seed_replicate=1),), release="none", lock_hash="", code_sha=""
    )
    assert features_lacking(reseeded, mirror) == ["test_split_c@1 for toy (1 split)"]
    assert len(build_features(reseeded, mirror)) == 1 and features_lacking(reseeded, mirror) == []
    # a step that names a column the task never had is no step whose columns were taken away: no note
    _value_toy("NamesNothing", FeatureSteps((("split", _SplitNoSuch()),)))
    broken = WorkBatch(items=(toy_item(task, method="NamesNothing"),), release="none", lock_hash="", code_sha="")
    assert build_features(broken, mirror) == []
    assert features_lacking(broken, mirror) == ["test_split_no_such@1 for toy (1 split)"]
    elsewhere = tmp_path / "elsewhere"  # the note travels as an entry does: from the cache into another mirror
    fetched = item_module.prefetch_features(
        batch, elsewhere, env=RunEnv(out=tmp_path, feature_cache=str(mirror / "features"))
    )
    assert note in fetched and features_lacking(batch, elsewhere) == []
    record = run_item(batch.items[0], env=RunEnv(out=tmp_path / "out", mirror=mirror, feature_cache_mode="require"))
    assert record.status == "ok", record.failure
    assert record.timing.feature_cache == {"take": "off"}


def test_a_split_on_which_the_type_step_drops_the_columns_of_the_group_context_gets_a_note(tmp_path):
    """The one numeric column is constant on the train rows of fold 0, so the group context runs on fold 1 only."""
    settings = dataclasses.replace(
        ToySystem.settings,
        name="DefaultStepsConstant",
        pipeline=dataclasses.replace(SYSTEM_PIPELINE, features=DEFAULT_FEATURES),
    )
    cls = type("DefaultStepsConstant", (ToySystem,), {"settings": settings})
    register_method(MethodEntry(name="DefaultStepsConstant", cls=cls, configs=({},)), replace=True)
    rows = np.arange(240)
    words = np.array(["alpha beta gamma", "delta epsilon", "zeta eta theta iota", "kappa lambda mu", "nu xi omicron"])
    frame = pd.DataFrame(
        {
            "k": np.where(rows % 3 == 0, rows % 7, 1.0),  # the folds of the toy task take every third row
            "note": words[rows % 5] + " " + words[(rows // 5) % 5],
            "y": rows % 2,
            "g": rows % 39,
        }
    )
    task, mirror = toy_task(tmp_path, frame=frame, group="g", group_context="all_rows"), tmp_path / "mirror"
    items = tuple(toy_item(task, method="DefaultStepsConstant", fold=fold) for fold in (0, 1))
    batch = WorkBatch(items=items, release="none", lock_hash="", code_sha="")
    assert features_lacking(batch, mirror) == [
        "group_context@3 for toy (2 splits)",
        "text_tfidf@1 for toy (2 splits)",
    ]
    written = build_features(batch, mirror)
    of_context = sorted(
        path.rsplit("/", 1)[1].split("-")[0] + Path(path).suffix for path in written if "group_c" in path
    )
    assert of_context == ["r0_f0.unused", "r0_f1.parquet"], written
    assert features_lacking(batch, mirror) == []
    required = {"mirror": mirror, "feature_cache_mode": "require"}
    used = []
    for item in items:
        record = run_item(item, env=RunEnv(out=tmp_path / "out", **required))
        assert record.status == "ok", record.failure
        used.append(record.timing.feature_cache.get("group_context"))
    assert used == [None, "hit"]


_ENCODED_ROWS: list[int] = []
_ENCODED_OFFLINE: list[str | None] = []


@element("test_row_sum", version=1)
@dataclass(frozen=True)
class _RowSum(RowEncoder):
    """Per row the sum of every feature, twice: stands in for a model that reads the whole row."""

    def reads(self, info):
        return list(info.features)

    def weights(self):
        return (HubWeights("toy/reader", "a" * 40, refs=()),)

    def encode(self, X, columns):
        _ENCODED_ROWS.append(len(X))
        _ENCODED_OFFLINE.append(os.environ.get("HF_HUB_OFFLINE"))
        time.sleep(0.2)
        total = X.select_dtypes("number").sum(axis=1).to_numpy()
        return {c: np.stack([total, -total], axis=1).astype(np.float16) for c in columns}


@element("test_from_cells", version=1)
@dataclass(frozen=True)
class _FromCells(FeatureStep):
    """Replaces column ``a`` by its cells, centred on the train rows."""

    scope: ClassVar = "split"
    cached: ClassVar = True

    def encoder(self):
        return _RowSum()

    def consumes(self, info):
        return ["a"]

    def width(self, info):
        return 2

    def fit(self, X, info, y=None, cells=None):
        return cells["a"].astype(np.float64).mean(axis=0)

    def transform(self, X, state=None, cells=None):
        return pd.DataFrame(cells["a"] - state, index=X.index, columns=["a.0", "a.1"])


def test_the_cells_of_a_row_encoder_are_built_once_per_dataset_and_no_run_reads_them(tmp_path, monkeypatch):
    _value_toy("CellsToy", FeatureSteps((("enc", _FromCells()),)))
    task, mirror, cells = toy_task(tmp_path, n=120), tmp_path / "mirror", tmp_path / "cells"
    items = tuple(toy_item(task, method="CellsToy", fold=fold) for fold in (0, 1))
    batch = WorkBatch(items=items, release="none", lock_hash="", code_sha="")
    declared = _RowSum().weights()[0]

    def fetch(repo, *, repo_type, revision, allow_patterns, cache_dir):  # the Hub, for a repository of one file
        fetched.append((repo, revision))
        snapshot = declared.snapshot(cache_dir)
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}")

    fetched: list[tuple[str, str]] = []
    mock_sha = hashlib.sha256(b"{}").hexdigest()
    monkeypatch.setattr("huggingface_hub.snapshot_download", fetch)
    _ENCODED_ROWS.clear()
    _ENCODED_OFFLINE.clear()
    written = build_features(batch, mirror, cells=cells)
    assert _ENCODED_ROWS == [120], "every row of the dataset once, for both splits"
    # the commit the encoder declares is fetched into the mirror once, and the encoder reads it with the Hub offline
    files = {"config.json": mock_sha}
    assert fetched == [("toy/reader", "a" * 40)] and declared.fetched(mirror / "hub") == files
    assert _ENCODED_OFFLINE == ["1"] and fetch_encoder_weights(batch, mirror) == {f"toy/reader@{'a' * 40}": files}
    assert fetched == [("toy/reader", "a" * 40)], "a mirror that holds the commit asks the Hub for nothing"
    assert len(written) == 2 and all(name.endswith(".parquet") for name in written)
    assert list(cells.rglob("cells.json")) and not list(mirror.rglob("*.npy"))
    assert features_lacking(batch, mirror) == []
    for item in items:  # a run reads the entry of its split: it has no cells, and the encoder is never called
        env = RunEnv(out=tmp_path / "out", mirror=mirror, feature_cache_mode="require")
        record = run_item(item, env=env)
        assert record.status == "ok", record.failure
        assert record.timing.feature_cache == {"enc": "hit"} and record.timing.cached_fit_s > 0
    assert _ENCODED_ROWS == [120]
    # without a folder for cells the encoder runs on the rows of each split: its train rows, then its test rows
    other = tmp_path / "other"
    assert len(build_features(batch, other)) == 2 and len(_ENCODED_ROWS) == 5 and sum(_ENCODED_ROWS[1:]) == 240


def test_a_step_reads_first_what_no_step_before_it_reads(tmp_path):
    task = toy_task(tmp_path, n=120)
    steps = FeatureSteps((("two", _ValueTwo()), ("split", _SplitC()), ("slow", _SlowDouble()), ("up", _ValueUpper())))
    assert steps.first_reads(task.info) == {
        "two": (["c", "a"], ["c", "a"]),
        "split": (["c"], []),
        "slow": (["a"], []),
        "up": (["c"], []),
    }
    assert steps.dataset_cached(task.info) == {"two"}
    alone = FeatureSteps((("slow", _SlowDouble()), ("up", _ValueUpper()), ("two", _ValueTwo())))
    assert alone.dataset_cached(task.info) == {"up"}, "a split step is no step with an entry of the dataset"
    assert alone.first_reads(task.info)["two"] == (["c", "a"], [])
    behind_a_fold_step = FeatureSteps((("fold", _FoldOnC()), ("up", _ValueUpper())))
    assert behind_a_fold_step.dataset_cached(task.info) == {"up"}, "a fold step runs inside a fit, after the others"


def test_the_entries_built_for_a_batch_are_the_ones_its_items_and_a_later_run_read(tmp_path, monkeypatch):
    register_method(MethodEntry(name="CachedToy", cls=_CachedToy, configs=({}, {})), replace=True)
    task = toy_task(tmp_path, n=600)
    sampled = {"sampler": dataclasses.asdict(ref_of(StratifiedSubsample(max_rows=200)))}
    items = [toy_item(task, method="CachedToy", config=config, study=sampled) for config in (0, 1)]
    plain = toy_item(task, method="CachedToy", fold=1)
    batch = WorkBatch(items=(*items, plain), release="none", lock_hash="", code_sha="")
    mirror, out = tmp_path / "mirror", tmp_path / "out"
    prepare(batch, mirror, env=RunEnv(out=out))
    said = []
    written = build_features(batch, mirror, say=said.append)
    # one entry for the rows of the container both capped configs draw within, one for the item of another split
    assert len(written) == 2 and len(said) == 2 and "split steps" in said[0]
    fits = []
    monkeypatch.setattr(_SlowDouble, "fit", lambda self, X, info, y=None: fits.append(len(X)))
    assert build_features(batch, mirror) == []  # an entry that exists is left as it is,
    assert fits == []  # and read, not computed again: building again costs what is still missing
    monkeypatch.undo()
    for item in batch.items:
        record = run_item(item, env=RunEnv(out=out, mirror=mirror, scratch=tmp_path / "scratch"))
        assert record.status == "ok", record.failure
        assert record.timing.feature_cache == {"slow": "hit"} and record.timing.cached_fit_s >= 0.4
    records = list(map(read_record, _item_dirs(out)))
    assert {record.data.n_fit_rows for record in records} == {200, 400}
    # a record says where the sampler of its method gave fewer rows than the container drew
    assert {(r.data.n_fit_rows, tuple(r.method.size_rules_fired)) for r in records} == {
        (200, (SAMPLE_BOUND,)),
        (400, ()),
    }

    # published, the entries reach the mirror of a later run of the same study
    shared = tmp_path / "shared"
    shared.mkdir()
    cache = FeatureCache(str(shared), mirror / "features")
    assert sorted(cache.publish()) == sorted([*written, written[0].split("/")[0] + "/step.json"])
    assert cache.publish() == []
    later = tmp_path / "later"
    fetched = prepare(
        WorkBatch(items=(items[1],), release="none", lock_hash="", code_sha=""),
        later,
        env=RunEnv(out=out, feature_cache=str(shared)),
    )
    assert len(fetched) == 2  # the entry of the sample and the step's description
    record = run_item(items[1], env=RunEnv(out=tmp_path / "out2", mirror=later, scratch=tmp_path / "scratch"))
    assert record.timing.feature_cache == {"slow": "hit"}
    with pytest.raises(ValueError, match="No cache is behind"):
        FeatureCache(None, mirror / "features").publish()

    # a folder nobody has published to yet holds nothing, and a publish creates it
    new = tmp_path / "not" / "there"
    unpublished = RunEnv(out=out, feature_cache=str(new))
    assert (
        prepare(WorkBatch(items=(items[1],), release="none", lock_hash="", code_sha=""), later, env=unpublished) == []
    )
    empty = FeatureCache(str(new), tmp_path / "empty")
    assert empty.prefetch(["slow@1-*/step.json"]) == [] and empty._fetch(written[0]) is None
    assert len(FeatureCache(str(new), mirror / "features").publish()) == 3 and new.is_dir()


def test_the_entries_of_a_sampled_test_side_hold_its_rows_and_are_entries_of_their_own(tmp_path):
    register_method(MethodEntry(name="CachedToy", cls=_CachedToy, configs=({},)), replace=True)
    task = toy_task(tmp_path, n=600)
    sample = SampledTest(max_rows=40)
    leaderboard = toy_item(task, method="CachedToy")
    study = toy_item(task, method="CachedToy", study_name="small", test_sample=sample.to_dict())
    batches = [WorkBatch(items=(item,), release="none", lock_hash="", code_sha="") for item in (leaderboard, study)]
    mirror, out = tmp_path / "mirror", tmp_path / "out"
    prepare(batches[0], mirror, env=RunEnv(out=out))

    written = [path for batch in batches for path in build_features(batch, mirror)]

    assert len(written) == 2, "the same train rows, and an entry per set of test rows"
    whole, sampled = (pd.read_parquet(mirror / "features" / path) for path in written)
    index = task.split(0, 0).test_index()
    seeds = Seeds.derive(task.seed, 0, 0, 0, 0)
    rows = index.rows[sample.positions(index, seed=seeds.data)]
    assert written[1] == written[0].replace(".parquet", f"-t{rows_hash(rows)}.parquet")
    assert (len(whole), len(sampled)) == (400 + 200, 400 + 40)
    assert set(sampled.index) == set(task.split(0, 0).train_index().y.index) | set(rows)
    assert [features_lacking(batch, mirror) for batch in batches] == [[], []]
    aside = mirror / "aside.parquet"  # the entry of a sample does not stand for the whole side's either
    (mirror / "features" / written[0]).rename(aside)
    lacking = [features_lacking(batch, mirror) for batch in batches]
    assert len(lacking[0]) == 1 and "slow" in lacking[0][0] and lacking[1] == []
    aside.rename(mirror / "features" / written[0])
    for item in (leaderboard, study):
        record = run_item(
            item, env=RunEnv(out=out, mirror=mirror, scratch=tmp_path / "scratch", feature_cache_mode="require")
        )
        assert record.status == "ok", record.failure
        assert record.timing.feature_cache == {"slow": "hit"}
    (mirror / "features" / written[1]).unlink()  # the entry of the whole side does not stand for the sample's
    lacking = [features_lacking(batch, mirror) for batch in batches]
    assert lacking[0] == [] and len(lacking[1]) == 1 and "slow" in lacking[1][0]
    lost = run_item(
        dataclasses.replace(study, attempt=1), env=RunEnv(out=out, mirror=mirror, feature_cache_mode="require")
    )
    assert lost.status == "failed" and "slow" in lost.failure.exception["message"]


def test_a_sample_of_the_test_side_that_cannot_be_scored_fails_its_item(tmp_path):
    register_toy()
    task = toy_task(tmp_path, n=240)  # binary, scored by the area under the curve: one row has one class
    one_row = toy_item(task, study_name="small", test_sample=SampledTest(max_rows=1).to_dict())

    record = run_item(one_row, env=toy_env(tmp_path))

    assert record.status == "failed" and record.scores is None
    raised = record.failure.exception
    assert (raised["raised_by"], raised["type"].rpartition(".")[2]) == ("harness", "SampleNotScoredError")
    assert "sample" in record.failure.exception["message"]
    enough = toy_item(task, study_name="small", test_sample=SampledTest(max_rows=40).to_dict())
    assert run_item(enough, env=toy_env(tmp_path)).status == "ok"


def _item_dirs(out: Path) -> list[Path]:
    return sorted(path.parent for path in out.rglob("record.json"))


def test_a_cache_on_the_hub_can_be_a_branch_of_a_repository(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    errors = pytest.importorskip("huggingface_hub.errors")
    # as the Hub answers for a branch nobody created; built without a response
    missing = errors.RevisionNotFoundError.__new__(errors.RevisionNotFoundError)
    moved = errors.HfHubHTTPError.__new__(errors.HfHubHTTPError)  # a commit on a parent that is no longer the head
    moved.response = SimpleNamespace(status_code=412)
    calls, local = [], tmp_path / "local"
    entry, other = "slow@1-abc/toy/k1/r0_f0-ff.parquet", "slow@1-abc/toy/k1/r0_f1-ee.parquet"
    for path in (entry, other):
        (local / path).parent.mkdir(parents=True, exist_ok=True)
        (local / path).write_bytes(b"entry")
    (local / ".cache").mkdir()  # what a download leaves next to the entries is no entry
    (local / ".cache" / "note").write_text("x")

    class Api:
        heads: ClassVar = []  # the commits of the branch, the newest last
        files: ClassVar = {"c0": ["README.md"], "c1": ["README.md", other]}
        racing: ClassVar = [True]  # another publisher commits ``other`` between the listing and the first upload

        def dataset_info(self, repo, **options):
            if not self.heads:
                raise missing
            return SimpleNamespace(sha=self.heads[-1])

        def create_branch(self, repo, **options):
            calls.append(("branch", repo, options["branch"], options["exist_ok"]))
            self.heads.append("c0")

        def list_repo_files(self, repo, **options):
            return self.files[options["revision"]]

        def upload_folder(self, **options):
            calls.append(("upload", options["revision"], options["parent_commit"], options["allow_patterns"]))
            if self.racing.pop():
                self.heads.append("c1")
                self.racing.append(False)
                raise moved

    def download(repo, path=None, **options):
        calls.append(("download", repo, options["revision"]))
        raise missing

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    cache = FeatureCache("org/name@feature-cache", local)
    # the entry the other publisher wrote meanwhile is left as it is: the second try writes what is still missing
    assert cache.publish() == [entry]
    assert calls == [
        ("branch", "org/name", "feature-cache", True),
        ("upload", "feature-cache", "c0", [entry, other]),
        ("upload", "feature-cache", "c1", [entry]),
    ]
    Api.files["c1"] = ["README.md", entry, other]
    assert cache.publish() == [] and len(calls) == 3  # a branch that exists is not created, and nothing is left
    assert cache._fetch("slow@1-abc/toy/k1/r0_f1-00.parquet") is None  # a branch that does not exist holds nothing
    assert cache.prefetch(["slow@1-*/step.json"]) == []
    assert calls[3:] == [("download", "org/name", "feature-cache")] * 2


def test_a_validation_report_that_fails_its_check_is_invalid(tmp_path):
    frame = pd.DataFrame({"a": np.arange(240.0), "g": np.repeat(np.arange(60), 4), "y": np.tile([0, 1, 1, 0], 60)})
    task = toy_task(tmp_path, frame=frame, group="g")
    ok = run_item(toy_item(task), env=toy_env(tmp_path))
    assert ok.status == "ok", ok.failure
    record = run_item(toy_item(task, config=4), env=toy_env(tmp_path))
    assert (record.failure.exit_cause, record.failure.stage) == ("invalid", "post")
    assert "validation report" in record.failure.exception["message"]


def _log_task(tmp_path, metric):
    """A toy regression task with ``metric``, and a toy system whose config 0 predicts three rows far outside."""
    register_method(MethodEntry(name="ToySystem", cls=ToySystem, configs=({"wild": 3}, {})), replace=True)
    frame = toy_frame(300, problem="regression")
    return toy_task(tmp_path, frame=frame, problem="regression", metric=metric)


def test_a_prediction_far_outside_a_transformed_target_is_held_to_its_range_and_scored(tmp_path):
    task = _log_task(tmp_path, shipped_as_log("rmse"))
    item, env = toy_item(task), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure  # the exponential of 1e6 has no value: unheld, the record is invalid

    targets = task.split(0, 0).train().y.to_numpy()
    low, high = targets.min(), targets.max()
    held = record.predictions.post_report["bounds"]
    arrays = read_arrays(env.item_dir(item.method, item.key))
    assert held == {
        "low": pytest.approx(2 * low - high),
        "high": pytest.approx(2 * high - low),
        "validation": 3 * len(arrays.validation.oof),  # three rows of every repeat
        "test": 3,
    }
    stored = [arrays.pred_test, *arrays.children, *arrays.validation.oof]
    assert all(np.max(pred.values) <= np.float32(held["high"]) for pred in stored)
    assert (arrays.pred_test.values == np.float32(held["high"])).sum() == 3
    assert np.isfinite(record.scores.test_error_raw) and np.isfinite(record.scores.val_error)

    usual = run_item(
        toy_item(task, config=1), env=env
    )  # a method within the range is left alone, and its record says so
    assert (usual.predictions.post_report["bounds"]["validation"], usual.predictions.post_report["bounds"]["test"]) == (
        0,
        0,
    )


@pytest.mark.parametrize("metric", ["rmse", shipped_as_log("normalized_gini")])
def test_a_task_scored_as_it_ships_or_by_the_order_alone_has_no_range(tmp_path, metric):
    task = _log_task(tmp_path, metric)
    item, env = toy_item(task), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure
    assert "bounds" not in record.predictions.post_report
    assert read_arrays(env.item_dir(item.method, item.key)).pred_test.values.max() == np.float32(WILD)


def test_the_range_moves_finite_values_only_and_its_end_has_an_inverse(tmp_path):
    train = _log_task(tmp_path, shipped_as_log("rmse")).split(0, 0).train()
    bounds = ValueBounds.of(train)
    values = np.array([np.inf, -np.inf, np.nan, WILD, -WILD, 0.0], dtype=np.float32)
    held, moved = bounds.hold(Predictions(values, kind="value", index=train.X.index[:6]))
    assert moved == 2  # a diverged model stays what it is: its record is invalid, as on a task without a transform
    assert np.array_equal(held.values[:3], values[:3], equal_nan=True)
    assert held.values[3] == np.float32(bounds.high) and held.values[4] == np.float32(bounds.low)

    scaled = dataclasses.replace(train, y=train.y * (700.0 / float(train.y.max())))  # up to 700 on a log scale
    wide = ValueBounds.of(scaled)
    assert wide.high >= 700.0 and np.isfinite(np.exp(wide.high))  # one span above 700 has no exponential


class _Fitted:
    """A fitted method that predicts a constant far outside, with no report of its own."""

    validation = None

    def predict(self, test):
        return Predictions(np.full(len(test), WILD, dtype=np.float32), kind="value", index=pd.RangeIndex(len(test)))


class _Reports(_Fitted):
    def report(self):
        return {"children_test": ("kept as it is",)}


def test_a_method_held_to_a_range_is_copied_and_pickled_like_any_other_and_keeps_its_own_report(tmp_path):
    train = _log_task(tmp_path, shipped_as_log("rmse")).split(0, 0).train()
    held = hold_to_range(_Fitted(), train)
    for again in (pickle.loads(pickle.dumps(held)), copy.copy(held), copy.deepcopy(held)):
        assert again.predict(range(3)).values.max() == np.float32(held.bounds_report["high"])
    assert not hasattr(held, "report")  # a method without a report gets none from the range
    assert hold_to_range(_Reports(), train).report() == {"children_test": ("kept as it is",)}


def test_the_scorer_a_system_is_handed_scores_what_the_run_would_store(tmp_path):
    train = _log_task(tmp_path, shipped_as_log("rmse")).split(0, 0).train()
    rows = train.X.index[:20].to_numpy()
    wild = Predictions(np.full(20, WILD), kind="value", index=pd.Index(rows))
    with pytest.raises(ValueError, match="overflow"):
        train.scorer.on(rows)(wild)
    scorer = held_scorer(train.scorer, train)
    assert np.isfinite(scorer.on(rows)(wild))
    assert scorer.on(rows).n_units == train.scorer.on(rows).n_units  # the rest is the scorer's own
    plain = toy_task(tmp_path / "plain", frame=toy_frame(300, problem="regression"), problem="regression")
    assert held_scorer(plain.split(0, 0).train().scorer, plain.split(0, 0).train()).__class__.__name__ != "HeldScorer"


def test_the_context_states_what_is_left_of_the_fit_budget(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    seen = {}
    fit = ToySystem.fit

    def spy(self, train, *, ctx):
        seen.update(
            budget_s=ctx.budget_s,
            cpus=ctx.cpus,
            metric=ctx.metric.name,
            scratch=ctx.scratch_dir.is_dir(),
            seeds=ctx.seeds,
        )
        ctx.progress(children_done=1)
        return fit(self, train, ctx=ctx)

    monkeypatch.setattr(ToySystem, "fit", spy)
    record = run_item(toy_item(task, budget=Budget(fit_s=50.0, predict_s=None)), env=toy_env(tmp_path))
    assert record.status == "ok"
    assert 49.0 < seen["budget_s"] <= 50.0 and seen["cpus"] >= 1 and seen["metric"] == "roc_auc" and seen["scratch"]
    assert seen["seeds"] == record.seeds


def test_an_item_is_explained_in_words_before_it_runs(tmp_path):
    task = toy_task(tmp_path, n=600)
    text = explain_item(toy_item(task, fold=1, budget=Budget(fit_s=3600.0, predict_s=1800.0, setup_s=900.0)))
    lines = text.splitlines()
    assert lines[0] == "ToySystem c0 on toy r0 f1 (system)"
    assert "  budget: fit 3,600 s, predict 1,800 s, setup 900 s" in lines
    assert any(line.startswith("  validation: default_validation@2 {'folds': 8,") for line in lines)
    # 400 train rows, of which seven of eight folds are one fit
    assert lines[-1] == "  largest single fit: 350 rows x 3 features; limits broken: none"
    unlimited = explain_item(toy_item(task, budget=Budget(fit_s=60.0, predict_s=None)))
    assert "  budget: fit 60 s, predict no limit, setup 900 s" in unlimited.splitlines()


@element("test_sampler_backwards", version=1)
@dataclass(frozen=True)
class Backwards:
    """Sixty rows of the train side, in descending position."""

    seeded: ClassVar[bool] = False

    def __call__(self, rows, *, budget, seed, ctx):
        return np.arange(len(rows))[::-1][:60]


@element("test_sampler_that_fails", version=1)
@dataclass(frozen=True)
class FailingSampler:
    seeded: ClassVar[bool] = True

    def __call__(self, rows, *, budget, seed, ctx):
        time.sleep(0.05)
        raise RuntimeError("no rows today")


def test_a_study_replaces_elements_and_the_record_names_them(tmp_path):
    task = toy_task(tmp_path, n=600)
    study = {"sampler": dataclasses.asdict(ref_of(StratifiedSubsample(max_rows=100)))}
    item, env = toy_item(task, study=study), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure
    assert record.pipeline["sampler"].id == "stratified_subsample"
    assert record.pipeline["sampler"].params == {
        "max_rows": 100,
        "max_cells": None,
        "min_rows": 1,
        "above_classes": None,
    }
    assert record.data.n_fit_rows == 100 and record.method.size_rules_fired == [SAMPLE_BOUND]
    assert record.timing.fit_s == pytest.approx(record.timing.parts["fit"] + record.timing.parts["sampler"])
    default = run_item(toy_item(task, fold=1), env=env)
    assert default.timing.fit_s == pytest.approx(default.timing.parts["fit"])  # the default sampler is on no clock
    # a sampler with a rule that leaves the task alone gives the rows of the container, and is on no clock either
    rule = {"sampler": dataclasses.asdict(ref_of(StratifiedSubsample(max_rows=100, above_classes=10)))}
    alone = run_item(toy_item(task, fold=1, study=rule), env=env)
    assert alone.status == "ok", alone.failure
    assert alone.pipeline["sampler"].params["above_classes"] == 10 and alone.method.size_rules_fired == []
    assert alone.data.fit_rows_hash == default.data.fit_rows_hash
    assert alone.timing.fit_s == pytest.approx(alone.timing.parts["fit"])
    # a sampler of the method that fails spent the method's time
    failing = {"sampler": dataclasses.asdict(ref_of(FailingSampler()))}
    failed = run_item(toy_item(task, fold=1, study=failing), env=toy_env(tmp_path / "failing"))
    assert failed.status == "failed" and failed.failure.stage == "sampler"
    assert failed.timing.fit_s == pytest.approx(failed.timing.parts["sampler"]) and failed.timing.fit_s >= 0.05
    assert settings_of(ToySystem, {}, {"validation": Holdout(0.2)}).pipeline.validation == Holdout(0.2)
    with pytest.raises(ValueError, match="none"):
        settings_of(ToySystem, {}, {"sampling": None})


def test_the_launcher_writes_the_failure_of_an_item_it_killed(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    item, env = toy_item(task), toy_env(tmp_path)
    assert item_status(item, env.out) == "missing"
    folder = env.item_dir(item.method, item.key)
    beat = {"time": 0.0, "open": [{"phase": "fit", "elapsed_s": 4000.0, "limit_s": 3600.0}, {"phase": "model", "elapsed_s": 3990.0, "limit_s": None}],
            "parts": {"warmup": 1.0}, "charged": {"fit": 4000.0, "predict": 0.0}, "peak_memory_gb": 3.5, "progress": {"children_done": 2}}  # fmt: skip
    recorder_module.write_json(folder / "heartbeat.json", beat)
    assert read_heartbeat(folder)["progress"] == {"children_done": 2}
    assert item_status(item, env.out) == "stale"
    monkeypatch.setattr(item_module.time, "time", lambda: 100.0)
    assert item_status(item, env.out) == "running"
    failure = record_failure(item, "hard_kill_timeout", -9, "log\nKilled", store=env.out)
    assert (failure.exit_cause, failure.stage, failure.progress) == ("hard_kill_timeout", "model", {"children_done": 2})
    assert item_status(item, env.out) == "failed"
    assert read_record(folder).failure == failure


def test_the_failure_of_an_item_killed_in_its_fit_names_the_dataset_build_of_its_heartbeat(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    item, env = toy_item(task, certificate="c0ffee"), toy_env(tmp_path)
    folder = env.item_dir(item.method, item.key)
    monkeypatch.setenv(recorder_module.ENV_LOCK_HASH, "lock-1")
    beats, fit = [], ToySystem.fit

    def spy(self, train, *, ctx):
        beats.append(read_heartbeat(folder))
        return fit(self, train, ctx=ctx)

    monkeypatch.setattr(ToySystem, "fit", spy)
    assert run_item(item, env=env).status == "ok"
    recorder_module.write_json(folder / "heartbeat.json", beats[0])  # what a kill inside the fit leaves behind
    record_failure(item, "hard_kill_timeout", -9, "Killed", store=env.out)
    record = read_record(folder)
    assert record.status == "failed" and record.item.fit_key == task.fit_key
    assert (record.versions.lock_hash, record.versions.certificate) == ("lock-1", "c0ffee")

    early = toy_item(task, fold=1)  # ended before its first heartbeat: nothing names its build
    record_failure(early, "preempted", -15, "the node went away", store=env.out)
    assert read_record(env.item_dir(early.method, early.key)).item.fit_key == ""


def test_the_pooled_array_is_stored_only_when_the_layers_do_not_give_it_back(tmp_path):
    from tabarena.method import Validation
    from tabarena.run.arrays import write_fit

    rng = np.random.default_rng(0)
    axis = pd.Index(np.arange(10, 40))
    fold_of = np.stack([np.arange(30) % 3, 3 + (np.arange(30) % 2)])
    fold_of[1, :4] = -1
    layers = rng.random((2, 30, 3)).astype(np.float32)
    oof = tuple(Predictions(layers[r][fold_of[r] >= 0], kind="proba", index=axis[fold_of[r] >= 0]) for r in range(2))
    pooled = ag_pooled(layers, fold_of)
    assert pooled.dtype == np.float32 and not np.isnan(pooled).any()
    np.testing.assert_array_equal(pooled[:4], layers[0][:4])
    same = Validation(oof=oof, fold_of=fold_of, kind="kfold", pooled=Predictions(pooled, kind="proba", index=axis))
    _, derived = write_fit(tmp_path / "same", axis, same)
    assert derived == {"pooled": "ag_pooled"}
    back = read_arrays_fit(tmp_path / "same")
    assert back.pooled is None
    np.testing.assert_array_equal(pooled_oof(back).values, pooled)
    np.testing.assert_array_equal(back.fold_of, fold_of)
    np.testing.assert_array_equal(back.oof[1].values, oof[1].values)

    other = (layers.mean(axis=0)).astype(np.float32)  # a mean in float32, over every row: other bits
    differs = Validation(
        oof=oof,
        fold_of=fold_of,
        kind="kfold",
        pooled=Predictions(other, kind="proba", index=axis),
        dropped=np.array([], dtype=int),
    )
    _, derived = write_fit(tmp_path / "differs", axis, differs)
    assert derived == {}
    np.testing.assert_array_equal(read_arrays_fit(tmp_path / "differs").pooled.values, other)


def read_arrays_fit(folder):
    from tabarena.run.arrays import write_test

    write_test(folder, Predictions(np.zeros(2, dtype=np.float32), kind="value", index=pd.Index([0, 1])), None)
    return read_arrays(folder).validation


def test_record_json_is_plain_and_complete(tmp_path):
    task = toy_task(tmp_path, problem="binary", metric="f1")
    item, env = toy_item(task), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure
    raw = json.loads((env.item_dir(item.method, item.key) / "record.json").read_text())
    assert raw["schema_version"] == 2 and raw["scores"]["metric"] == "f1"
    assert raw["pipeline"]["features"] == {"id": "feature_steps", "version": 1, "params": {"steps": []}}
    assert raw["pipeline"]["calibration"]["id"] == "none"
    assert record.scores.val_error is not None and 0.0 <= record.scores.val_error <= 1.0
    arrays = read_arrays(env.item_dir(item.method, item.key))
    assert arrays.pred_test.kind == "proba"  # the raw output; the labels the metric takes follow from it


def _fake_hub(monkeypatch, content: bytes = b"weights"):
    """Stand in for the Hub: a fetch writes one checkpoint into the cache it is given."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    calls = []

    def download(repo_id, *, repo_type, revision, allow_patterns, cache_dir):
        calls.append(revision)
        snapshot = Path(cache_dir) / f"{repo_type}s--{repo_id.replace('/', '--')}" / "snapshots" / revision
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "net.ckpt").write_bytes(content)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return calls


def test_a_mirror_filled_for_another_batch_names_the_weights_it_lacks(tmp_path, monkeypatch):
    """A launch reads this before it starts a machine: on the machine every item of the method would fail."""
    _fake_hub(monkeypatch)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache_of_the_machine"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    task = toy_task(tmp_path)
    plain, weighted = toy_item(task), toy_item(task, method="WeightsToy")
    both = WorkBatch(items=(plain, weighted), release="none", lock_hash="", code_sha="")
    mirror, env = tmp_path / "mirror", RunEnv(out=tmp_path / "out")
    prepare(WorkBatch(items=(plain,), release="none", lock_hash="", code_sha=""), mirror, env=env)

    assert mirror_lacks(both, mirror) == [f"the weights toy/net@{TOY_WEIGHTS.commit} of WeightsToy"]
    assert mirror_lacks(both, mirror, methods=[plain.method]) == []
    assert mirror_lacks(both, mirror, datasets=["another"]) == []
    prepare(both, mirror, env=env)
    assert mirror_lacks(both, mirror) == []


def test_a_mirror_names_the_tasks_of_a_release_it_does_not_hold(tmp_path, monkeypatch):
    from data_foundry.release import RELEASE_STORE_ENV, build_release
    from data_foundry.task import TaskRef, source_from_frame

    from tabarena.run import WorkItem

    RELEASE, rows = "Toy-v1@2026.12.1", np.arange(240)
    splits = [(rows[rows % 3 != k], rows[rows % 3 == k]) for k in range(3)]
    sources = [
        source_from_frame(
            toy_frame(240, problem=problem), name=name, target="y", metric=metric, splits=splits, problem_type=problem
        )
        for name, problem, metric in (("toy_binary", "binary", "roc_auc"), ("toy_reg", "regression", "rmse"))
    ]
    build_release(RELEASE, sources, tmp_path / "released")
    monkeypatch.setenv(RELEASE_STORE_ENV, str(tmp_path / "released"))
    register_toy()
    budget = Budget(fit_s=60.0, predict_s=60.0, setup_s=60.0)

    def batch(*names):
        items = tuple(WorkItem("ToySystem", 0, TaskRef(name=name, release=RELEASE), 0, 0, budget) for name in names)
        return WorkBatch(items=items, release=RELEASE, lock_hash="", code_sha="")

    both, mirror, env = batch("toy_binary", "toy_reg"), tmp_path / "mirror", RunEnv(out=tmp_path / "out")
    (nothing,) = mirror_lacks(both, tmp_path / "nobody_prepared")
    assert nothing.startswith(f"the release {RELEASE}")
    prepare(batch("toy_binary"), mirror, env=env)
    assert mirror_lacks(both, mirror) == ["the task toy_reg"]
    assert mirror_lacks(both, mirror, datasets=["toy_binary"]) == []
    assert mirror_lacks(batch("not_released"), mirror) == [
        f"the task not_released, which the release {RELEASE} does not hold"
    ]
    prepare(both, mirror, env=env)
    assert mirror_lacks(both, mirror) == []


def test_prepare_fetches_declared_weights_and_an_item_reads_them_with_the_hub_offline(tmp_path, monkeypatch):
    calls = _fake_hub(monkeypatch)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache_of_the_machine"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    WeightsToy.read.clear()
    task = toy_task(tmp_path)
    item = toy_item(task, method="WeightsToy")
    batch = WorkBatch(items=(item,), release="none", lock_hash="", code_sha="")
    mirror = tmp_path / "mirror"

    without = run_item(item, env=RunEnv(out=tmp_path / "early", mirror=mirror))  # a mirror nobody prepared
    assert without.status == "failed" and "prepare" in without.failure.exception["message"]

    prepare(batch, mirror, env=RunEnv(out=tmp_path / "out"))
    assert calls == [TOY_WEIGHTS.commit]
    assert TOY_WEIGHTS.fetched(mirror / "hub") is not None
    assert WeightsToy.read == [("1", TOY_WEIGHTS.commit, b"weights")]  # its warm-up ran against the fetch
    WeightsToy.read.clear()

    record = run_item(item, env=RunEnv(out=tmp_path / "out", mirror=mirror))
    assert record.status == "ok", record.failure
    assert WeightsToy.read == [("1", TOY_WEIGHTS.commit, b"weights")]
    assert record.method.settings["weights"] == [
        {
            "repo": "toy/net",
            "commit": TOY_WEIGHTS.commit,
            "files": [],
            "refs": ["main"],
            "repo_type": "model",
            "folder_env": "",
        }
    ]
    assert os.environ["HF_HUB_CACHE"] == str(tmp_path / "cache_of_the_machine") and "HF_HUB_OFFLINE" not in os.environ
