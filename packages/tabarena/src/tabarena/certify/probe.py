"""How certify runs a method: a work item on a toy task, in this process, in a fresh one or in a fork, and a
direct fit whose fitted object stays in memory.

An item run goes through :func:`tabarena.run.run_item`, so a check sees a method the way the benchmark runs it.
A direct fit repeats the same steps without a record, for the checks that need the fitted object itself.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from data_foundry.task import Predictions, RowScorer

from tabarena.method import FitContext, build, method_entry, settings_of
from tabarena.pipeline import check_validation, feature_rows, hold_to_range
from tabarena.pipeline.element import ref_of
from tabarena.run import Budget, RunEnv, RunRecord, Seeds, WorkItem, read_arrays, read_record, run_item
from tabarena.run.row_ids import RowIds, fit_on_opaque_rows

if TYPE_CHECKING:
    from collections.abc import Callable

    from data_foundry.task import Task, TestData, TrainData

    from tabarena.method import Fitted, Method, MethodSettings
    from tabarena.run import CoreArrays

CHILD_REPORT = "child_report.json"
EXIT_HANG = 124
"""The exit code of a child that was killed at its time limit."""
FLOAT_NOISE = 1e-6
"""A distance at or below this is rounding."""
NOISE_FACTOR = 3.0
"""A distance counts as a change when it is above this multiple of the method's run-to-run noise."""


class RunFailedError(RuntimeError):
    """A run that a check needs ended without predictions."""


def distance(a: Predictions, b: Predictions) -> float:
    """How far two predictions of the same rows are apart.

    The mean absolute difference of probabilities, the share of rows with another label, or the mean absolute
    difference of values in standard deviations of the first.

    Raises:
        ValueError: The predictions are of other kinds or name other rows.
    """
    if a.kind != b.kind or len(a.index) != len(b.index) or not b.index.isin(a.index).all():
        raise ValueError("the two predictions are of other kinds or name other rows.")
    other = np.asarray(b.values)[b.index.get_indexer(a.index)]
    values = np.asarray(a.values)
    if a.kind == "label":
        return float(np.mean(values != other))
    gap = float(np.mean(np.abs(values.astype(np.float64) - other.astype(np.float64))))
    if a.kind == "value":
        return gap / (float(np.std(values)) or 1.0)
    return gap


def moved(gap: float, noise: float = 0.0, *, floor: float = FLOAT_NOISE) -> bool:
    """Whether a distance is a change: above rounding and above the method's own noise."""
    return gap > max(floor, NOISE_FACTOR * noise)


HUB_MIRROR_ENV = "TABARENA_CERTIFY_HUB"
"""The Hub cache of a run mirror the probe runs read their declared weights from, when set."""


@dataclass(frozen=True, eq=False)
class CountingScorer(RowScorer):
    """A task scorer that writes every call to a file: the process and the rows it was called on.

    It pickles into a worker process like the scorer it stands for, and the file collects the calls of all.
    """

    log: str = ""

    def score(self, pred: Predictions) -> float:
        """Note the call, then score."""
        line = json.dumps({"pid": os.getpid(), "rows": [int(row) for row in pred.index]})
        with Path(self.log).open("a") as file:
            file.write(line + "\n")
        return super().score(pred)

    @classmethod
    def around(cls, scorer: Any, log: Path) -> CountingScorer:
        """The counting scorer of the rows of ``scorer``.

        Raises:
            TypeError: ``scorer`` is not Data Foundry's row scorer.
        """
        if not isinstance(scorer, RowScorer):
            raise TypeError(
                f"the train side holds a {type(scorer).__name__}; only Data Foundry's RowScorer is counted."
            )
        return cls(info=scorer.info, scoring=scorer.scoring, rows=scorer.rows, log=str(log))

    @staticmethod
    def calls(log: Path) -> list[dict[str, Any]]:
        """The calls a log holds."""
        if not log.is_file():
            return []
        return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


@dataclass(frozen=True)
class Outcome:
    """One item run."""

    record: RunRecord
    arrays: CoreArrays | None
    """``None`` for a run that failed."""
    folder: Path
    seconds: float
    exit_code: int | None = None
    """The exit code of the run's process, for a run in a child."""
    child: dict[str, Any] | None = None
    """What an observed child wrote about its imports and the files it opened."""

    def ok(self) -> Outcome:
        """This run, which has to have succeeded.

        Raises:
            RunFailedError: The run failed.
        """
        if self.record.status != "ok" or self.arrays is None:
            failure = self.record.failure
            exception = (failure.exception or {}) if failure is not None else {}
            cause = "no failure record" if failure is None else f"{failure.exit_cause} in {failure.stage}"
            text = f"{exception.get('type', '')}: {exception.get('message', '')}"[:400]
            raise RunFailedError(f"the run in {self.folder} failed ({cause}): {text}")
        return self


@dataclass
class Direct:
    """A fit outside a run: the method, the rows it saw and its fitted object."""

    method: Method
    train: TrainData
    test: TestData
    steps: Any
    fitted: Fitted
    post: Any
    ctx: FitContext
    seconds: float
    train_ids: RowIds | None = None
    """The ids the train rows were handed under; the task scorer's calls in the fit name these."""

    def predict(self, rows: np.ndarray | None = None, *, final: bool = False) -> Predictions:
        """The prediction of test rows (positions into the test side; all by default), raw or after the kept
        post-processing.
        """
        test = self.test
        if rows is not None:
            rows = np.asarray(rows, dtype=np.int64)
            taken = {
                f.name: getattr(test, f.name).iloc[rows]
                for f in dataclasses.fields(test)
                if hasattr(getattr(test, f.name), "iloc") and len(getattr(test, f.name)) == len(test.X)
            }
            test = dataclasses.replace(test, **taken)
        return self.predict_on(test, final=final)

    def predict_on(self, test: TestData, *, final: bool = False) -> Predictions:
        """The prediction of a test side the check made, such as the test rows with decoys among them."""
        raw = self.fitted.predict(self.steps.transform(test))
        return self.post.transform(raw) if final else raw


MODEL_FIT_S = 3_600.0
"""The fit budget of a probe run of a model: a cap, since a model on a toy task ends long before it."""

SYSTEM_FIT_S = 120.0
"""The fit budget of a probe run of a system.

A system searches for as long as its budget lasts, so under the cap of a model every probe run would take an
hour. The checks read what a run does and never how good it is, and two minutes are enough for that.
"""


@dataclass
class Probe:
    """Runs one config of a method for the checks.

    Args:
        method: The registered method.
        folder: Where tasks, results and logs go.
        config: The position in the method's config list.
        inner_folds: The inner folds of a run, for a method whose splitter has a ``folds`` parameter above it;
            ``None`` keeps the method's own.
        budget: The budget of a run; when ``None``, a fit budget of :data:`MODEL_FIT_S` for a model and of
            :data:`SYSTEM_FIT_S` for a system, with an hour for the prediction.
        timeout_s: Seconds a child process may take.
        pipeline: Pipeline elements every run replaces, by element name, as an item stores them
            (:func:`~tabarena.run.plan.stored_study`): the pipeline of an entrant that departs from the method's
            own. ``None`` runs the method's own.
    """

    method: str
    folder: Path
    config: int = 0
    inner_folds: int | None = 3
    budget: Budget | None = None
    timeout_s: float = 3_600.0
    pipeline: dict[str, Any] | None = None
    _runs: dict[str, Outcome] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.folder = Path(self.folder)
        self.entry = method_entry(self.method)
        if self.budget is None:
            fit_s = SYSTEM_FIT_S if self.entry.kind == "system" else MODEL_FIT_S
            self.budget = Budget(fit_s=fit_s, predict_s=3_600.0, setup_s=900.0)

    @property
    def own_settings(self) -> MethodSettings:
        """The settings of the config as the benchmark runs it."""
        return settings_of(self.entry.cls, self.entry.config(self.config))

    @property
    def settings(self) -> MethodSettings:
        """The settings the probe runs the config with: its own, with the probe's :attr:`pipeline` on top."""
        return settings_of(self.entry.cls, self.entry.config(self.config), self.pipeline)

    def study(self) -> dict | None:
        """The change a probe run makes to the method's pipeline: the probe's :attr:`pipeline`, and fewer inner
        folds of the method's own validation; ``None`` when there is neither.
        """
        study = dict(self.pipeline or {})
        validation = self.own_settings.pipeline.validation
        folds = getattr(validation, "folds", None)
        if "validation" in study or self.inner_folds is None or not isinstance(folds, int) or folds <= self.inner_folds:
            return study or None
        fewer = dataclasses.replace(validation, folds=self.inner_folds)
        return {**study, "validation": dataclasses.asdict(ref_of(fewer))}

    def item(self, task: Task, *, fold: int = 0, seed_replicate: int = 0, budget: Budget | None = None) -> WorkItem:
        """The work item of the config on one outer split of a task."""
        return WorkItem(
            method=self.method,
            config=self.config,
            task=task.ref,
            repeat=0,
            fold=fold,
            budget=budget or self.budget,
            seed_replicate=seed_replicate,
            study=self.study(),
        )

    def _env(self, tag: str) -> RunEnv:
        return RunEnv(out=self.folder / "runs" / tag, scratch=self.folder / "scratch", hub=self._hub())

    def hub(self) -> Path | None:
        """The Hub cache the runs read the method's declared weights from; ``None`` for a method that declares none."""
        return self._hub()

    def _hub(self) -> Path | None:
        """The Hub cache of the runs: the commits the method declares, fetched once, as ``prepare`` does for a run.

        A run mirror's Hub cache (:data:`HUB_MIRROR_ENV`) is used when one is set, so a machine without access to a
        gated repository reads the commits a launch shipped, as an item does.
        """
        weights = self.own_settings.weights
        if not weights:
            return None
        from tabarena.method.weights import HUB_FOLDER, fetch_weights

        hub = Path(os.environ.get(HUB_MIRROR_ENV) or self.folder / HUB_FOLDER)
        fetch_weights(weights, hub)  # fetches only the commits the cache lacks
        return hub

    def _outcome(self, item: WorkItem, env: RunEnv, record: RunRecord | None, started: float, **more: Any) -> Outcome:
        folder = env.item_dir(item.method, item.key)
        if record is None:
            record = read_record(folder)
        arrays = read_arrays(folder) if record is not None and record.status == "ok" else None
        if record is None:
            raise RunFailedError(f"the run in {folder} left no record (exit code {more.get('exit_code')}).")
        return Outcome(record, arrays, folder, time.perf_counter() - started, **more)

    def run(self, task: Task, tag: str, **item: Any) -> Outcome:
        """Run the config on a task in this process; a tag is run once."""
        if tag not in self._runs:
            started, env = time.perf_counter(), self._env(tag)
            work = self.item(task, **item)
            self._runs[tag] = self._outcome(work, env, run_item(work, env=env), started)
        return self._runs[tag]

    def run_child(self, task: Task, tag: str, *, fork: bool = False, observe: bool = False, **item: Any) -> Outcome:
        """Run the config on a task in a process of its own; a tag is run once.

        Args:
            task: The task.
            tag: The name of the run.
            fork: Run the item in a fork of a process that has imported what the method imports, as a worker does
                for a method that may fork. A fresh interpreter otherwise.
            observe: Have the child write the imports of its timed phases and the files it opened.
            **item: Fields of the work item.
        """
        if tag in self._runs:
            return self._runs[tag]
        started, env = time.perf_counter(), self._env(tag)
        work = self.item(task, **item)
        env.out.mkdir(parents=True, exist_ok=True)
        spec = env.out / "spec.json"
        spec.write_text(
            json.dumps(
                {
                    "item": work.to_dict(),
                    "out": str(env.out),
                    "scratch": str(env.scratch),
                    "hub": None if env.hub is None else str(env.hub),
                    "fork": fork,
                    "observe": observe,
                    "timeout_s": self.timeout_s,
                }
            )
        )
        with (env.out / "child.log").open("ab") as log:
            try:
                done = subprocess.run(  # noqa: S603 - this interpreter, a module of this package
                    [sys.executable, "-P", "-m", "tabarena.certify.child", str(spec)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    timeout=self.timeout_s + 60.0,
                    check=False,
                )
                code = done.returncode
            except subprocess.TimeoutExpired:
                code = EXIT_HANG
        report = env.out / CHILD_REPORT
        child = json.loads(report.read_text()) if report.is_file() else None
        if code == EXIT_HANG and read_record(env.item_dir(work.method, work.key)) is None:
            raise RunFailedError(f"the child of {tag} was killed after {self.timeout_s:,.0f} s without a record.")
        self._runs[tag] = self._outcome(work, env, None, started, exit_code=code, child=child)
        return self._runs[tag]

    def fit(
        self,
        task: Task,
        *,
        fold: int = 0,
        rows: Callable[[int], np.ndarray] | None = None,
        scorer_log: Path | None = None,
        seeds: Callable[[Seeds], Seeds] | None = None,
        pipeline: dict | None = None,
    ) -> Direct:
        """Fit the config on a train side with the steps of a run, and keep the fitted object.

        Args:
            task: The task.
            fold: The outer fold.
            rows: Given the number of sampled train rows, the positions to fit on; all of them by default.
            scorer_log: A file the task scorer writes its calls to.
            seeds: A change to the seeds the split derives.
            pipeline: Pipeline elements the fit replaces, by element name, as a run's ``pipeline`` does.
        """
        from tabarena.method.weights import pinned

        with pinned(self.own_settings.weights, self._hub()):  # the declared weights, read as an item reads them
            return self._fit(task, fold=fold, rows=rows, scorer_log=scorer_log, seeds=seeds, pipeline=pipeline)

    def _fit(
        self,
        task: Task,
        *,
        fold: int,
        rows: Callable[[int], np.ndarray] | None,
        scorer_log: Path | None,
        seeds: Callable[[Seeds], Seeds] | None,
        pipeline: dict | None = None,
    ) -> Direct:
        started = time.perf_counter()
        split = task.split(0, fold)
        study = {**(self.study() or {}), **(pipeline or {})} or None
        method = build(self.method, self.config, study)
        pipe = method.settings.pipeline
        drawn = Seeds.derive(task.seed, 0, fold, self.config)
        drawn = drawn if seeds is None else seeds(drawn)
        method.warmup(task.info.problem_type)
        ctx = FitContext.local(drawn, time_limit=self.budget.fit_s, metric=task.info.metric)
        index = split.train_index()
        picked = pipe.sampler(index, budget=task.info.row_budget, seed=drawn.data, ctx=ctx)
        fit_rows, model_rows = feature_rows(pipe.sampler, picked, index.default_rows)
        train = split.train(fit_rows)
        if rows is not None and model_rows is None:
            train = train.take(rows(len(train)))
        elif rows is not None:
            model_rows = model_rows[rows(len(model_rows))]
        steps, train = pipe.features.fit_transform(train)
        if model_rows is not None:  # the steps are fitted on the draw of Data Foundry, the model on fewer rows
            train = train.take(model_rows)
        seen = train
        if scorer_log is not None:  # the method's calls are counted; the post-processing below scores uncounted
            seen = dataclasses.replace(train, scorer=CountingScorer.around(train.scorer, scorer_log))
        # as a run hands them: in a random order under ids (the counting scorer logs the ids)
        fitted, ids = fit_on_opaque_rows(lambda handed: method.fit(handed, ctx=ctx), seen, drawn.data)
        fitted = hold_to_range(fitted, train)
        check_validation(fitted.validation, train)
        post = pipe.fit_post(fitted.validation, train, seed=drawn.data)
        fitted.prepare_predict()
        seconds = time.perf_counter() - started
        return Direct(method, train, split.test(), steps, fitted, post, ctx, seconds, train_ids=ids)
