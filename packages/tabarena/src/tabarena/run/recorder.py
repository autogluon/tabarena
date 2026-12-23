"""The run-time side of a record: the heartbeat, the clocks, and the final write.

An item's folder holds ``heartbeat.json`` while the item runs, the array files once predictions exist, and
``record.json``, which is written last. A launcher reads the heartbeat to see which deadline applies and to
write the failure record of an item it had to kill.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.metadata
import json
import os
import shutil
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import psutil

from tabarena.pipeline import FeatureCache, pooled_oof, validation_error
from tabarena.run import arrays
from tabarena.run.budget import deadline
from tabarena.run.machine import GB, Machine, RunEnv, peak_gpu_memory_gb
from tabarena.run.record import (
    DataRefs,
    FailureRecord,
    ItemKey,
    MethodRef,
    PredictionRefs,
    Resources,
    RunRecord,
    Timing,
    Versions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from data_foundry.task import Predictions, Scores, Task, TrainData

    from tabarena.method import Fitted, MethodSettings
    from tabarena.pipeline import FittedPost, FittedSteps
    from tabarena.run.seeds import Seeds
    from tabarena.run.work import WorkItem

RECORD_FILE, HEARTBEAT_FILE, INFO_FILE = "record.json", "heartbeat.json", "info.json"
HEARTBEAT_S = 30.0
"""Seconds between two writes of the heartbeat."""
SAMPLE_S = 2.0
"""Seconds between two readings of the memory in use."""
STALE_S = 300.0
"""A heartbeat older than this belongs to an item that no longer runs."""
CLOCKS = ("fit", "predict")
OBSERVERS: list[Callable[[str, bool], None]] = []
"""Called with a phase and ``True`` when it starts, and with ``False`` when it ends. An audit that reads the state
of the process around the clocks adds itself here; an observer must not raise."""
ENV_LOCK_HASH = "TABARENA_LOCK_HASH"
TRACEBACK_CHARS = 8_000


class DeadlineExceededError(RuntimeError):
    """A phase ran past its deadline: 1.1 times its limit plus the grace."""

    def __init__(self, phase: str, elapsed: float, limit: float):
        super().__init__(f"{phase} took {elapsed:,.0f} s against a limit of {limit:,.0f} s.")
        self.phase, self.elapsed, self.limit = phase, elapsed, limit


class InvalidOutputError(ValueError):
    """A method returned something a record cannot hold: a prediction for other rows, a report that fails its check."""


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return ""


def write_json(path: Path, data: dict | str) -> None:
    """Write a JSON file in one step, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data, default=_plain, indent=1)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        file.write(text)
    os.replace(file.name, path)


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return str(value)


class Recorder:
    """Times the phases of one item, keeps its heartbeat, and writes its record.

    Attributes:
        cache: The feature cache bound to the item's split, or ``None`` when the run reads none.
        folder: The item's folder.
        scratch: A folder on local disk for the method; removed when the item ends.
    """

    def __init__(self, item: WorkItem, settings: MethodSettings, seeds: Seeds, *, env: RunEnv, task: Task | None):
        self.item, self.settings, self.seeds, self.env, self.task = item, settings, seeds, env, task
        self.folder = env.item_dir(item.method, item.key)
        self.folder.mkdir(parents=True, exist_ok=True)
        scratch_root = env.scratch or Path(tempfile.gettempdir())
        scratch_root.mkdir(parents=True, exist_ok=True)
        self.scratch = Path(tempfile.mkdtemp(dir=scratch_root, prefix="tabarena-item-"))
        self.machine = Machine.detect(self.scratch)
        self.parts: dict[str, float] = {}
        self.steps: FittedSteps | None = None
        self.progress: dict[str, Any] = {}
        self.manifest_sha256: str | None = None
        self.failed_stage: str | None = None
        self._open: list[tuple[str, float, float | None]] = []  # phase, start, limit
        self._peak_rss = 0
        self._stop = threading.Event()
        self._process = psutil.Process()
        self.cache = self._feature_cache()
        self.size_rules: list[str] = []
        """The size rules that acted before the method's fit, such as the bound of its sampler."""
        self.own_draw = type(settings.pipeline.sampler).__name__ != "ContainerSample"
        """Whether the seconds of the sampler count as fit. They do for a sampler the method names, until the item
        sees that it gave the rows Data Foundry drew."""
        self._beat()
        self._thread = threading.Thread(target=self._heartbeat, name="tabarena-heartbeat", daemon=True)
        self._thread.start()

    @classmethod
    def start(
        cls,
        item: WorkItem,
        settings: MethodSettings,
        seeds: Seeds,
        *,
        env: RunEnv | None = None,
        task: Task | None = None,
    ) -> Recorder:
        """Open the item's folder and start its heartbeat.

        Args:
            item: The work item.
            settings: The resolved settings of its method.
            seeds: The item's seeds.
            env: The folders of the run; from the environment when ``None``.
            task: The item's task. It binds the feature cache and names the dataset build in the record.
        """
        return cls(item, settings, seeds, env=env or RunEnv.from_environment(), task=task)

    def _feature_cache(self) -> FeatureCache | None:
        env, task = self.env, self.task
        if task is None or env.feature_cache_mode == "off" or (env.mirror is None and env.feature_cache is None):
            return None
        local = (env.mirror / "features") if env.mirror is not None else self.scratch / "features"
        cache = FeatureCache(env.feature_cache, local, mode=env.feature_cache_mode)
        fp = task.spec.fingerprints
        return cache.bound(
            dataset=task.name, data_fp=fp.data, fit_key=task.fit_key, repeat=self.item.repeat, fold=self.item.fold
        )

    # ------------------------------------------------------------------ clocks
    @contextlib.contextmanager
    def timed(self, phase: str, *, limit: float | None = None) -> Iterator[None]:
        """Time a phase. ``fit`` and ``predict`` are the two clocks; any other name is a part.

        Args:
            phase: The clock or part. Phases nest: a part inside ``fit`` is on the fit clock already.
            limit: Seconds the phase may take. A phase that returns after its deadline raises.

        Raises:
            DeadlineExceededError: The phase took longer than 1.1 times ``limit`` plus the grace. A clock
                and the ``features`` part count a feature-cache hit as :meth:`charged` does.
        """
        for observe in OBSERVERS:
            observe(phase, True)
        start = time.perf_counter()
        self._open.append((phase, start, limit))
        self._beat()
        try:
            yield
        except BaseException:
            if self.failed_stage is None:
                self.failed_stage = self._open[-1][0]
            raise
        finally:
            elapsed = time.perf_counter() - start
            for observe in OBSERVERS:
                observe(phase, False)
            self._open.remove((phase, start, limit))
            self.parts[phase] = self.parts.get(phase, 0.0) + elapsed
        over, counted = deadline(limit), self._counted(phase, elapsed)
        if over is not None and counted > over:
            self.failed_stage = phase
            raise DeadlineExceededError(phase, counted, limit)

    def charged(self, clock: str) -> float:
        """The seconds on a clock so far: the measured ones and a phase that is still open.

        A feature step read from the cache counts with the seconds its entry stored, and the seconds its read
        took are taken off. A method is charged the same with the cache and without it.
        """
        open_now = sum(time.perf_counter() - start for phase, start, _ in self._open if phase == clock)
        total = self._counted(clock, self.parts.get(clock, 0.0) + open_now)
        if clock == "fit" and self.own_draw:
            total += self.parts.get("sampler", 0.0)
        return total

    def cached_steps(self, clock: str) -> dict[str, float]:
        """Per feature step read from the cache, its stored seconds that belong on a clock."""
        if self.steps is None:
            return {}
        keys = ("fit", "train") if clock == "fit" else ("test",)
        entries = self.steps.cached_seconds.items()
        return {name: float(sum(entry.get(key) or 0.0 for key in keys)) for name, entry in entries}

    def cached(self, clock: str) -> float:
        """The stored seconds of feature-cache hits that belong on a clock."""
        return float(sum(self.cached_steps(clock).values()))

    def read(self, clock: str) -> float:
        """The measured seconds inside a clock's phase that went into reading feature-cache hits."""
        if self.steps is None:
            return 0.0
        return self.steps.read_seconds("train" if clock == "fit" else "test")

    def _counted(self, phase: str, elapsed: float) -> float:
        """The measured seconds of a phase as its deadline counts them.

        A clock, and the feature steps inside the fit clock, count a cache hit with its stored seconds and
        without the seconds of its read. Every other phase counts as measured.
        """
        clock = "fit" if phase == "features" else phase
        return elapsed + self.cached(clock) - self.read(clock) if clock in CLOCKS else elapsed

    def left(self, phase: str) -> float:
        """The limit of a clock minus what is charged to it; infinite without a limit."""
        limit = self.item.budget.limit(phase)
        return float("inf") if limit is None else max(0.0, limit - self.charged(phase))

    def features(self, steps: FittedSteps) -> None:
        """Name the fitted feature steps, so the stored seconds of their cache hits count on the clocks."""
        self.steps = steps

    def note(self, **progress: Any) -> None:
        """Add to what the heartbeat says about progress (children done, rounds done)."""
        self.progress.update(progress)

    # --------------------------------------------------------------- heartbeat
    def _heartbeat(self) -> None:
        last = time.monotonic()
        while not self._stop.wait(SAMPLE_S):
            self._sample()
            if time.monotonic() - last >= HEARTBEAT_S:
                last = time.monotonic()
                with contextlib.suppress(OSError):
                    self._beat()

    def _sample(self) -> None:
        try:
            rss = self._process.memory_info().rss
            for child in self._process.children(recursive=True):
                with contextlib.suppress(psutil.Error):
                    rss += child.memory_info().rss
        except psutil.Error:
            return
        self._peak_rss = max(self._peak_rss, rss)

    def _beat(self) -> None:
        now = time.perf_counter()
        phases = [
            {"phase": p, "elapsed_s": self._counted(p, now - start), "limit_s": limit} for p, start, limit in self._open
        ]
        write_json(
            self.folder / HEARTBEAT_FILE,
            {
                "time": time.time(),
                "pid": os.getpid(),
                "item": self.item.to_dict(),
                "fit_key": "" if self.task is None else self.task.fit_key,
                "lock_hash": os.environ.get(ENV_LOCK_HASH, ""),
                "open": phases,
                "parts": self.parts,
                "charged": {clock: self.charged(clock) for clock in CLOCKS},
                "peak_memory_gb": self._peak_rss / GB,
                "progress": self.progress,
            },
        )

    def close(self) -> None:
        """Stop the heartbeat and remove the scratch folder."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=SAMPLE_S * 2)
        self._sample()
        shutil.rmtree(self.scratch, ignore_errors=True)

    # ----------------------------------------------------------------- records
    def _item_key(self) -> ItemKey:
        from tabarena.method.history import method_version

        item, task = self.item, self.task
        return ItemKey(
            method=item.method,
            method_version=method_version(item.method, self.settings),
            config=item.config,
            dataset=item.task.name,
            fit_key="" if task is None else task.fit_key,
            repeat=item.repeat,
            fold=item.fold,
            seed_replicate=item.seed_replicate,
            attempt=item.attempt,
            study=item.study_name,
            fallback=item.fallback,
        )

    def _settings_dict(self) -> dict:
        fields = dataclasses.fields(self.settings)
        return {f.name: _jsonable(getattr(self.settings, f.name)) for f in fields if f.name != "pipeline"}

    def _method_ref(self, report: Any = None) -> MethodRef:
        own = {f.name for f in dataclasses.fields(report)} if report is not None else set()
        values = {name: getattr(report, name) for name in MethodRef.model_fields if name in own}
        values.setdefault("model_type", self.item.method)
        values["size_rules_fired"] = [*self.size_rules, *values.get("size_rules_fired", ())]
        return MethodRef(**{**values, "settings": self._settings_dict()})

    def _versions(self, report: Any = None) -> Versions:
        return Versions(
            tabarena=_version("tabarena"),
            autogluon=_version("autogluon.core"),
            data_foundry=_version("data_foundry"),
            method_package=getattr(report, "method_package", "") or "",
            lock_hash=os.environ.get(ENV_LOCK_HASH, ""),
            fetched_files=dict(getattr(report, "fetched_files", None) or {}),
            api_versions=list(getattr(report, "api_versions", None) or []),
            certificate=self.item.certificate,
        )

    def _resources(self, report: Any = None) -> Resources:
        machine = self.machine
        return Resources(
            cpus=machine.cpus,
            gpus=machine.gpus,
            memory_gb=machine.memory_gb,
            disk_gb=machine.disk_gb,
            peak_memory_gb=self._peak_rss / GB,
            peak_gpu_memory_gb=peak_gpu_memory_gb(),
            memory_estimate_gb=getattr(report, "memory_estimate_gb", None),
            gpu_memory_estimate_gb=getattr(report, "gpu_memory_estimate_gb", None),
            machine=machine.name,
        )

    def _timing(self, report: Any = None) -> Timing:
        steps = self.steps
        parts = dict(self.parts)
        if steps is not None:
            parts["features"] = float(sum(steps.seconds.values()))
            parts["features_test"] = float(sum(steps.test_seconds.values()))
            parts["feature_cache_read"], parts["feature_cache_read_test"] = self.read("fit"), self.read("predict")
        own = {f.name for f in dataclasses.fields(report)} if report is not None else set()
        values = {name: getattr(report, name) for name in Timing.model_fields if name in own}
        fit_s = self.parts.get("fit", 0.0) - self.read("fit")
        return Timing(
            **values,
            fit_s=fit_s + (self.parts.get("sampler", 0.0) if self.own_draw else 0.0),
            predict_s=self.parts.get("predict", 0.0) - self.read("predict"),
            cached_fit_s=self.cached("fit"),
            cached_predict_s=self.cached("predict"),
            fits_at_predict=bool(self.settings.fits_at_predict),
            parts=parts,
            feature_cache={} if steps is None else dict(steps.cache_use),
            cached_step_s={
                name: {"fit": seconds, "predict": self.cached_steps("predict").get(name, 0.0)}
                for name, seconds in self.cached_steps("fit").items()
            },
        )

    def finish(
        self,
        scores: Scores,
        *,
        train: TrainData,
        fitted: Fitted,
        post: FittedPost,
        raw: Predictions,
        final: Predictions,
    ) -> RunRecord:
        """Write the arrays and the record of a run that succeeded.

        Args:
            scores: The scores of the test predictions.
            train: The sampled train rows as the method received them, after the feature steps.
            fitted: The fitted method.
            post: Calibration and the decision rule as fitted.
            raw: The model's raw output on the test rows.
            final: The scored prediction.
        """
        with self.timed("save"):
            validation, info = fitted.validation, train.info
            report = fitted.report() if hasattr(fitted, "report") else None
            files = arrays.write_test(self.folder, raw, None if _same(post.transform(raw), final) else final)
            fit_files, derived = arrays.write_fit(self.folder, train.y.index, validation)
            files.update(fit_files)
            files.update(arrays.write_children(self.folder, getattr(report, "children_test", ()) or ()))
            raw_info = getattr(report, "info", None)
            if raw_info:
                write_json(self.folder / INFO_FILE, raw_info)
                files[INFO_FILE] = arrays.sha256_file(self.folder / INFO_FILE)
            val_rows = None
            if validation is not None:
                pooled = pooled_oof(validation)
                val_rows = pooled.index
                scores = dataclasses.replace(scores, val_error=validation_error(post, pooled, train))
            dropped = None if validation is None else validation.dropped
            steps = self.steps
            data = DataRefs(
                release=self.item.task.release,
                manifest_sha256=self.manifest_sha256,
                uuid="" if self.task is None else self.task.spec.uuid,
                problem_type=info.problem_type,
                n_fit_rows=len(train),
                n_test_rows=len(raw.index),
                test_sample=self.item.test_sample,
                n_features_in=train.X.shape[1] if steps is None else steps.n_features_in,
                n_features_model=getattr(report, "n_features_model", None) or train.X.shape[1],
                fit_rows_hash=arrays.rows_hash(train.y.index),
                val_rows_hash=None if val_rows is None else arrays.rows_hash(val_rows),
                fold_of_hash=None
                if validation is None
                else arrays.array_hash(np.asarray(validation.fold_of, dtype=np.int32)),
                val_kind=None if validation is None else validation.kind,
                oof_coverage=None if val_rows is None else len(val_rows) / max(len(train), 1),
                child_fit_rows=list(getattr(report, "child_fit_rows", None) or []),
                classes_fitted=getattr(report, "classes_fitted", None),
                rows_dropped=0 if dropped is None else len(dropped),
                dropped_rows_hash=None
                if dropped is None or not len(dropped)
                else arrays.rows_hash(train.y.index[dropped]),
                train_labels_hash=arrays.labels_hash(train.y),
                test_labels_hash=scores.test_labels_hash,
            )
            held = getattr(fitted, "bounds_report", None)  # of a task whose value predictions are held to a range
            post_report = {**post.report, **({"bounds": held} if isinstance(held, dict) else {})}
            predictions = PredictionRefs(
                files=files, post_params=_jsonable(post.params), post_report=_jsonable(post_report), derived=derived
            )
            reported = _jsonable(fitted.metadata() or {})
        self.close()
        record = RunRecord(
            status="ok",
            item=self._item_key(),
            method=self._method_ref(report),
            pipeline=self.settings.pipeline.refs(),
            seeds=self.seeds,
            data=data,
            scores=scores,
            timing=self._timing(report),
            resources=self._resources(report),
            predictions=predictions,
            versions=self._versions(report),
            method_reported=reported,
        )
        write_json(self.folder / RECORD_FILE, record.model_dump_json(indent=1))
        return record

    def fail(self, error: BaseException, *, train: TrainData | None = None) -> RunRecord:
        """Write the record of a run that raised.

        Args:
            error: What was raised.
            train: The sampled train rows, when the run got that far: the shape of the data in the failure record.
        """
        stage = self.failed_stage or (self._open[-1][0] if self._open else "setup")
        self.close()
        failure = FailureRecord(
            exit_cause=exit_cause(error),
            stage=stage,
            exception=describe(error),
            progress=_jsonable(self.progress),
            budget_use={
                "budget": dataclasses.asdict(self.item.budget),
                "parts": dict(self.parts),
                "charged": {clock: self.charged(clock) for clock in CLOCKS},
                "peak_memory_gb": self._peak_rss / GB,
                "memory_gb": self.machine.memory_gb,
            },
            data_shape=_shape(train, self.task),
        )
        failure.signature = FailureRecord.sign(failure.exit_cause, failure.stage, failure.exception)
        record = RunRecord(
            status="failed",
            failure=failure,
            item=self._item_key(),
            method=self._method_ref(),
            pipeline=self.settings.pipeline.refs(),
            seeds=self.seeds,
            timing=self._timing(),
            resources=self._resources(),
            versions=self._versions(),
        )
        write_json(self.folder / RECORD_FILE, record.model_dump_json(indent=1))
        return record


def exit_cause(error: BaseException) -> str:  # noqa: PLR0911 - one return per cause
    """The exit cause of an exception raised inside an item."""
    if isinstance(error, DeadlineExceededError):
        return "predict_timeout" if error.phase == "predict" else "hard_kill_timeout"
    if isinstance(error, InvalidOutputError):
        return "invalid"
    names = {cls.__name__ for cls in type(error).__mro__}
    if "TimeLimitExceeded" in names:
        return "graceful_time_limit"
    text = str(error).lower()
    gpu_names = {"OutOfMemoryError", "NotEnoughCudaMemoryError"}  # torch's error, AutoGluon's check before a fit
    if names & gpu_names or "cuda out of memory" in text or "cuda error: out of memory" in text:
        return "oom_gpu"
    if isinstance(error, MemoryError) or "NotEnoughMemoryError" in names:
        return "oom_host"
    if isinstance(error, KeyboardInterrupt):
        return "signal"
    return "exception"


_HARNESS = tuple(Path(__file__).resolve().parents[1] / name for name in ("run", "pipeline", "method", "store"))
"""The folders of the code a run executes around a method."""


def describe(error: BaseException) -> dict:
    """An exception as a failure record stores it: type, message, the innermost frame, a capped traceback."""
    frames = traceback.extract_tb(error.__traceback__)
    inner = frames[-1] if frames else None
    text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    ours = inner is not None and any(Path(inner.filename).is_relative_to(folder) for folder in _HARNESS)
    return {
        "type": f"{type(error).__module__}.{type(error).__qualname__}",
        "message": str(error)[:2_000],
        "frame": "" if inner is None else f"{Path(inner.filename).name}:{inner.name}",
        "raised_by": "harness" if ours else "method",
        "traceback": text[-TRACEBACK_CHARS:],
    }


def _shape(train: TrainData | None, task: Task | None) -> dict:
    if train is not None:
        info = train.info
        rows, features = train.X.shape
    elif task is not None:
        info = task.info
        rows, features = max(f.n_train for f in task.spec.split_facts), len(info.features)
    else:
        return {}
    classes = None if info.classes is None else len(info.classes)
    return {"rows": rows, "features": features, "classes": classes, "cells": rows * features}


def _same(a: Predictions, b: Predictions) -> bool:
    if a.kind != b.kind or not a.index.equals(b.index):
        return False
    x, y = np.asarray(a.values), np.asarray(b.values)
    if x.shape != y.shape:
        return False
    return bool(np.array_equal(x, y, equal_nan=x.dtype.kind == "f"))


def _jsonable(value: Any) -> Any:
    """Plain JSON data of a nested structure of dicts, sequences, numpy values and dataclasses."""
    return json.loads(json.dumps(value, default=_plain))


def read_record(folder: Path) -> RunRecord | None:
    """The record of the item in ``folder``, or ``None`` when it has none."""
    path = Path(folder) / RECORD_FILE
    return RunRecord.model_validate_json(path.read_text()) if path.is_file() else None


def read_heartbeat(folder: Path) -> dict | None:
    """The last heartbeat of the item in ``folder``, or ``None`` when it never started."""
    path = Path(folder) / HEARTBEAT_FILE
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None
