"""One work item: one model config or system on one outer split.

:func:`run_item` holds the benchmark protocol. Test labels are read in one place (``Split.score``), test rows
are loaded after fit has returned, and a method receives train rows, a context and later test rows; it never
holds the split or the task. The item of a study can predict a sample of the test side
(:class:`~tabarena.run.sampled_test.SampledTest`): the plan names it, and it is drawn here from the role keys
of the test side, without a label or a feature.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from data_foundry.task import (
    Split,
    Task,
    open_split as _open_split,
)

from tabarena.method import FitContext, build, build_method
from tabarena.method.history import method_version
from tabarena.method.weights import HUB_FOLDER, fetch_weights, pinned
from tabarena.pipeline import (
    SAMPLE_BOUND,
    ContainerSample,
    FeatureCache,
    build_cell_entries,
    build_dataset_entries,
    build_split_entries,
    check_validation,
    feature_rows,
    hold_to_range,
    ref_of,
)
from tabarena.pipeline.elements.features import rows_hash
from tabarena.pipeline.post import as_scored
from tabarena.run.machine import Machine, RunEnv
from tabarena.run.record import FailureRecord, ItemKey, MethodRef, RunRecord, Versions
from tabarena.run.recorder import (
    HEARTBEAT_FILE,
    RECORD_FILE,
    STALE_S,
    InvalidOutputError,
    Recorder,
    read_heartbeat,
    write_json,
)
from tabarena.run.row_ids import fit_on_opaque_rows
from tabarena.run.sampled_test import SampleNotScoredError, sampled_rows
from tabarena.run.seeds import Seeds

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from data_foundry.task import TrainIndex

    from tabarena.method import Runner
    from tabarena.pipeline import Pipeline
    from tabarena.pipeline.elements.features import FeatureSteps
    from tabarena.run.work import WorkBatch, WorkItem

DATA_FOLDER = "data"
"""The folder of a run mirror that holds the release: the tasks of the batch."""


def open_split(item: WorkItem, env: RunEnv | None = None) -> tuple[Task, Split]:
    """The task and the outer split of a work item, from the run mirror; nothing is downloaded with one."""
    env = env or RunEnv.from_environment()
    store = None if env.mirror is None or item.task.path is not None else env.mirror / DATA_FOLDER
    return _open_split(item.task, item.repeat, item.fold, store=store)


def run_item(
    item: WorkItem,
    *,
    runner: Runner | None = None,
    env: RunEnv | None = None,
    on_error: Literal["record", "raise"] = "record",
) -> RunRecord:
    """Run one work item and write its record.

    Args:
        item: The work item.
        runner: Where the method's code runs; this process when ``None``.
        env: The folders of the run; from the environment when ``None``.
        on_error: ``record`` returns the failed record of a run that raised; ``raise`` writes it and raises.

    Returns:
        The record, with the status ``ok`` or ``failed``.
    """
    env = env or RunEnv.from_environment()
    started = time.perf_counter()
    task, split = open_split(item, env)
    method = build_method(item, runner)
    pipe = method.settings.pipeline
    seeds = Seeds.derive(task.seed, item.repeat, item.fold, item.config, item.seed_replicate)
    record = Recorder.start(item, method.settings, seeds, env=env, task=task)
    record.parts["open"] = time.perf_counter() - started
    record.manifest_sha256 = _manifest_sha256(item, env)
    budget, train = item.budget, None
    try:
        with pinned(method.settings.weights, env.hub_cache):
            ctx = FitContext.of(item, seeds, record)
            with record.timed("test_sample"):
                test_rows, record.cache = _test_sample(item, split, seeds.data, record.cache)
            with record.timed("warmup", limit=budget.setup_s):
                method.warmup(task.info.problem_type)
            with record.timed("sampler", limit=budget.limit("sampler")):
                index = split.train_index()
                rows = pipe.sampler(index, budget=task.info.row_budget, seed=seeds.data, ctx=ctx)
                record.own_draw = not np.array_equal(rows, index.default_rows)
                if record.own_draw and len(rows) < len(index.default_rows):
                    record.size_rules.append(SAMPLE_BOUND)
            with record.timed("read"):
                fit_rows, model_rows = feature_rows(pipe.sampler, rows, index.default_rows)
                train = split.train(fit_rows)
                release_read_memory()
            with record.timed("fit", limit=record.left("fit")):
                with record.timed("features", limit=budget.limit("features")):
                    steps, train = pipe.features.fit_transform(train, cache=record.cache)
                    if model_rows is not None:  # the steps are fitted on the draw of Data Foundry, the model on fewer
                        train = train.take(model_rows)
                    record.features(steps)
                with record.timed("model"):
                    fitted, _ = fit_on_opaque_rows(lambda handed: method.fit(handed, ctx=ctx), train, seeds.data)
                    fitted = hold_to_range(fitted, train)
                with record.timed("post", limit=budget.limit("post")):
                    _checked(fitted.validation, train)
                    post = pipe.fit_post(fitted.validation, train, seed=seeds.data)
            with record.timed("read_test"):
                test = split.test(test_rows)
                release_read_memory()
            with record.timed("prepare_predict", limit=budget.setup_s):
                fitted.prepare_predict()
            with record.timed("predict", limit=budget.predict_s):
                raw = fitted.predict(steps.transform(test))
                final = post.transform(raw)
            with record.timed("score"):
                scores = _scored(split, final, raw, test_rows)
            return record.finish(scores, train=train, fitted=fitted, post=post, raw=raw, final=final)
    except BaseException as error:
        failed = record.fail(error, train=train)
        if on_error == "raise" or not isinstance(error, Exception):
            raise
        return failed


def release_read_memory() -> None:
    """Hand the memory Arrow freed after a read back to the host.

    Data Foundry reads a split through Arrow, whose memory pool keeps the buffers of the parquet read once the
    frame is built: on a task of a million rows a frame of 4 GB left the process at 92 GB, and a fit then ran out
    of the host's memory with most of it held by the pool. Nothing Arrow still holds is released.
    """
    import pyarrow as pa

    pa.default_memory_pool().release_unused()


def _checked(validation, train) -> None:
    try:
        check_validation(validation, train)
    except ValueError as error:
        raise InvalidOutputError(f"The method's validation report fails its check: {error}") from error


def _test_sample(
    item: WorkItem, split: Split, data_seed: int, cache: FeatureCache | None
) -> tuple[np.ndarray | None, FeatureCache | None]:
    """The test rows an item predicts, as positions into the test side, and the feature cache of those rows.

    ``None`` stands for the whole test side: the item names no sample, or its sample has room for every row.
    A split entry of the cache holds the outputs of a step on the rows of both sides, so the entries of a
    sampled test side are entries of their own.
    """
    if item.test_sample is None:
        return None, cache
    index = split.test_index()
    rows = sampled_rows(item.test_sample, index, seed=data_seed)
    if rows is None or cache is None:
        return rows, cache
    return rows, cache.on_test_rows(rows_hash(index.rows[rows]))


def _scored(split: Split, final, raw, test_rows: np.ndarray | None = None):
    """The scores of the final prediction and of the raw output, the latter as labels when the metric takes labels."""
    try:
        scores = split.score(final, raw=as_scored(raw, split.task.info), rows=test_rows)
    except ValueError as error:
        raise InvalidOutputError(f"The method's test predictions cannot be scored: {error}") from error
    if test_rows is not None and not math.isfinite(scores.test_error):
        raise SampleNotScoredError(
            f"The metric gives no finite score on the {len(test_rows):,} sampled test rows of this split, as when "
            "a class it needs is not among them. The study needs another sample of the test side, as a rule a "
            "larger one."
        )
    return scores


def _manifest_sha256(item: WorkItem, env: RunEnv) -> str | None:
    """The sha256 of the manifest of the release the item reads, or ``None`` for a task read by its path."""
    if item.task.release is None or item.task.path is not None:
        return None
    from data_foundry.release import get_release

    store = None if env.mirror is None else env.mirror / DATA_FOLDER
    return hashlib.sha256(get_release(item.task.release, store=store).manifest.to_bytes()).hexdigest()


def prepare(batch: WorkBatch, mirror: str | Path, *, env: RunEnv | None = None) -> list[str]:
    """Fill the run mirror once per run.

    The mirror gets the tasks of the batch, the Hub commits the methods declare as their weights
    (``<mirror>/hub``, :func:`tabarena.method.weights.fetch_weights`), and the feature cache entries the items
    can read (:func:`prefetch_features`). Each method's warm-up runs once: against the fetched commits with the
    Hub offline when the method declares weights, so a declaration that lacks a file fails here, and against the
    cache of this machine otherwise.

    Args:
        batch: The planned items.
        mirror: The run mirror.
        env: Names the feature cache behind the mirror; from the environment when ``None``.

    Returns:
        The feature cache entries that were fetched into ``<mirror>/features``.
    """
    from data_foundry.release import get_release

    mirror = Path(mirror)
    released = sorted({item.task.name for item in batch.items if item.task.path is None})
    if released:
        get_release(batch.release).mirror(mirror / DATA_FOLDER, datasets=released)
    methods = [
        build(name, config, json.loads(study))
        for name, config, study in sorted(
            {(i.method, i.config, json.dumps(i.study, sort_keys=True)) for i in batch.items}
        )
    ]
    fetch_weights([w for method in methods for w in method.settings.weights], mirror / HUB_FOLDER)
    for method in methods:
        with pinned(method.settings.weights, mirror / HUB_FOLDER):
            method.warmup()  # no task here, so no dummy fit: the item runs that
    return prefetch_features(batch, mirror, env=env)


def mirror_lacks(
    batch: WorkBatch, mirror: str | Path, *, methods: Iterable[str] = (), datasets: Iterable[str] = ()
) -> list[str]:
    """What a run mirror lacks for the items of a batch: the files of a task, or the weights a method declares.

    A mirror is filled for one batch (:func:`prepare`). One that was filled for another batch fails every item of
    a method whose weights it lacks and of a task whose files it lacks, on the machine and after its setup. A
    launch reads this before it starts a machine.

    Args:
        batch: The planned items.
        mirror: The run mirror.
        methods: Look at the items of these methods only.
        datasets: Look at the items of these datasets only.

    Returns:
        One line per task and per declared commit that is missing; empty for a mirror that holds all of them.
    """
    from data_foundry.release import get_release

    mirror, methods, datasets = Path(mirror), set(methods), set(datasets)
    items = [
        item
        for item in batch.items
        if (not methods or item.method in methods) and (not datasets or item.task.name in datasets)
    ]
    lacks: list[str] = []
    released = sorted({item.task.name for item in items if item.task.path is None})
    if released:
        try:
            release = get_release(batch.release, store=mirror / DATA_FOLDER)
        except (OSError, ValueError, KeyError) as error:
            lacks.append(f"the release {batch.release} ({type(error).__name__}: {error})")
        else:
            for name in released:
                try:
                    entry = release.manifest.entry(name)
                except KeyError:
                    lacks.append(f"the task {name}, which the release {batch.release} does not hold")
                    continue
                if entry.store is None and not all(release.store.has(file) for file in entry.files):
                    lacks.append(f"the task {name}")
    built = sorted({(item.method, item.config, json.dumps(item.study, sort_keys=True)) for item in items})
    for name, config, study in built:
        for weights in build(name, config, json.loads(study)).settings.weights:
            line = f"the weights {weights.repo}@{weights.commit} of {name}"
            placed = not weights.folder_env or weights.placed(mirror / HUB_FOLDER).is_dir()
            if (weights.fetched(mirror / HUB_FOLDER) is None or not placed) and line not in lacks:
                lacks.append(line)
    return lacks


class SamplerDrawError(RuntimeError):
    """The sampler of an item raised where a launch draws its rows to name their feature cache entries."""


def features_lacking(
    batch: WorkBatch, mirror: str | Path, *, methods: Iterable[str] = (), datasets: Iterable[str] = ()
) -> list[str]:
    """The cached feature steps that have no entry in a run mirror for the items of a batch.

    A run that requires its cached steps (``RunEnv.feature_cache_mode``) fails an item on an entry its mirror
    lacks, on the machine and after its setup. A launch of such a run reads this before it starts a machine. It
    looks at the files of the mirror and computes no step, so it finds a step without an entry for the rows of
    an item: a cache that was not built or fetched for the batch, the entries of another version of the step,
    entries of the whole test side for a study that samples it, or entries of other train rows than the
    feature steps of the item's method are fitted on (the rows the container gives, for a method whose sampler
    draws rows of its own and not within the draw of the container). Both samples are drawn here as the run
    draws them, from the labels and the role keys of the split, without a feature, in the context of this
    machine: a sampler that reads the cores, the memory or the card of its context is not known here as its
    worker knows it. An entry for other parameters or
    other steps before it than the item asks for shows on the machine only. A value or
    row step has an entry only where it is the first to read every one of its columns
    (:meth:`~tabarena.pipeline.elements.features.FeatureSteps.dataset_cached`), and is looked at only there. A split
    step is expected to have one on every task that has columns for it, by what the task declares, whatever
    reads them before it: the type step reads the columns of the group context and leaves them in place.
    What the steps before it leave of those columns on a split shows only when they run. Where they leave
    none, the step does not run and has no entry, and the builder of the entries leaves a note in its place
    (:meth:`~tabarena.pipeline.feature_cache.FeatureCache.note_unused`), which counts here for the items with
    that sampler, those feature steps and that data seed. A step that names only columns its task does not
    have gets neither and is reported for good; the step suite refuses such a step
    (:func:`~tabarena.pipeline.checks.check_feature_step`).

    Args:
        batch: The planned items.
        mirror: The run mirror, with the tasks of the batch in it.
        methods: Look at the items of these methods only.
        datasets: Look at the items of these datasets only.

    Returns:
        One line per step and task without an entry; empty when every step has one for every split. Where the
        rows that lack an entry are a sampler's own draw and not the rows the container gives, the line names
        the sampler.

    Raises:
        SamplerDrawError: The sampler of an item raised on its split; the item would fail on its machine.
    """
    mirror, methods, datasets = Path(mirror), set(methods), set(datasets)
    cache = FeatureCache(None, mirror / "features")
    steps_of: dict[tuple, tuple[FeatureSteps, str, Callable, str]] = {}
    reads_of: dict[tuple, tuple[dict, set[str]]] = {}
    tasks: dict[str, Task] = {}
    looked: set[tuple] = set()
    drawn: dict[tuple, FeatureCache] = {}
    fit_rows: dict[tuple, tuple[str, bool]] = {}
    machine = Machine.detect()
    splits: dict[tuple[str, str, str], set[tuple[int, int]]] = {}
    for item in batch.items:
        if (methods and item.method not in methods) or (datasets and item.task.name not in datasets):
            continue
        method = (item.method, item.config, json.dumps(item.study, sort_keys=True))
        if method not in steps_of:
            pipe = build(item.method, item.config, item.study).settings.pipeline
            drawn_by = pipe.refs()["sampler"]
            steps_of[method] = (pipe.features, _steps_elements(pipe), pipe.sampler, f"{drawn_by.id}@{drawn_by.version}")
        if item.task.name not in tasks:
            store = None if item.task.path is not None else mirror / DATA_FOLDER
            tasks[item.task.name] = Task.open(item.task, store=store)
        task, (features, elements, sampler, whose) = tasks[item.task.name], steps_of[method]
        seeds = Seeds.derive(task.seed, item.repeat, item.fold, item.config, item.seed_replicate)
        context = _steps_context(elements, seeds.data)
        bound = _split_cache(cache, task, item, seeds.data, drawn)
        if (method, task.name) not in reads_of:
            reads_of[method, task.name] = (features.first_reads(task.info), features.dataset_cached(task.info))
        reads, by_dataset = reads_of[method, task.name]
        for name, (columns, _) in reads.items():
            step = features[name]
            ref = ref_of(step)
            # where a step stands differs by pipeline, so one that is not looked at here leaves no mark
            expected = step.cached and (step.scope == "split" or name in by_dataset)
            noted = context if step.scope == "split" else ""  # an entry or a note is of one sampler and a seed
            tested = bound.split.get("test_rows", "") if step.scope == "split" else ""
            key = (json.dumps(dataclasses.asdict(ref), sort_keys=True), task.name, item.repeat, item.fold, noted)
            key = (*key, tested)
            if not expected or key in looked:
                continue
            looked.add(key)
            if step.scope == "split":
                at = (context, task.name, item.repeat, item.fold)
                if at not in fit_rows:
                    ctx = _sampler_context(seeds, machine, mirror, task)
                    index = task.split(item.repeat, item.fold).train_index()
                    try:
                        fit_rows[at] = _fit_rows_hash(sampler, index, task, seeds, ctx)
                    except Exception as err:
                        raise SamplerDrawError(
                            f"The sampler {whose} of {item.method} raised on {task.name} (repeat {item.repeat}, fold "
                            f"{item.fold}), so the item would fail on its machine: {type(err).__name__}: {err}"
                        ) from err
                rows, own_draw = fit_rows[at]
                held = bound.split_built(step, context=context, rows_hash=rows)
                rows = f", rows of {whose}" if own_draw else ""
            else:
                paths = bound.paths(step, list(columns), upstream=[], rows_hash="")
                held, rows = all((cache.local / path).exists() for path in paths.values()), ""
            if not held:
                splits.setdefault((f"{ref.id}@{ref.version}", task.name, rows), set()).add((item.repeat, item.fold))
    return [
        f"{step} for {name} ({len(found):,} {'split' if len(found) == 1 else 'splits'}{rows})"
        for (step, name, rows), found in sorted(splits.items())
    ]


def _sampler_context(seeds: Seeds, machine: Machine, scratch: Path, task: Task) -> FitContext:
    """The context of a sampler that draws outside the run of an item: for the entries of a cache, or to name them."""
    return FitContext(
        seeds=seeds,
        cpus=machine.cpus,
        gpus=machine.gpus,
        memory_gb=machine.method_memory_gb,
        gpu_memory_gb=machine.gpu_memory_gb,
        scratch_dir=scratch,
        metric=task.info.metric,
    )


def _fit_rows_hash(sampler: Callable, index: TrainIndex, task: Task, seeds: Seeds, ctx: FitContext) -> tuple[str, bool]:
    """The hash that names the train rows the feature steps of a fit are fitted on, without reading them.

    They are the rows the sampler draws, or the draw of Data Foundry for a sampler that draws within it
    (:func:`~tabarena.pipeline.feature_rows`). A split hands a fit its rows in ascending row position, whatever
    the order a sampler gives them in.

    Returns:
        The hash, and whether the rows are a draw of the sampler's own and not the rows the container gives.
    """
    drawn = sampler(index, budget=task.info.row_budget, seed=seeds.data, ctx=ctx)
    rows = np.sort(np.asarray(feature_rows(sampler, drawn, index.default_rows)[0]))
    return rows_hash(index.y.index[rows]), not np.array_equal(rows, np.sort(np.asarray(index.default_rows)))


def _split_cache(cache: FeatureCache, task: Task, item: WorkItem, data_seed: int, drawn: dict) -> FeatureCache:
    """The cache bound to the split of an item and to the test rows it predicts; ``drawn`` keeps it per split.

    The sample of a study's item is drawn from the role keys of its test side, as the run draws it.
    """
    key = (task.name, item.repeat, item.fold, data_seed, json.dumps(item.test_sample, sort_keys=True))
    if key not in drawn:
        bound = cache.bound(
            dataset=task.name,
            data_fp=task.spec.fingerprints.data,
            fit_key=task.fit_key,
            repeat=item.repeat,
            fold=item.fold,
        )
        if item.test_sample is not None:
            _, bound = _test_sample(item, task.split(item.repeat, item.fold), data_seed, bound)
        drawn[key] = bound
    return drawn[key]


def _steps_elements(pipe: Pipeline) -> str:
    """The sampler and the feature steps of a pipeline, as one string.

    A sampler that draws within the draw of Data Foundry fits the feature steps on that draw, as the default
    sampler does, and is named as the default sampler: their notes and entries are the same.
    """
    refs = pipe.refs()
    sampler = ref_of(ContainerSample()) if getattr(pipe.sampler, "within_draw", False) else refs["sampler"]
    return json.dumps([dataclasses.asdict(sampler), dataclasses.asdict(refs["features"])], sort_keys=True)


def _steps_context(elements: str, data_seed: int) -> str:
    """Names the sampler, the feature steps and the data seed of an item.

    On one outer split of a task they fix the rows a fit draws and what the steps leave of their columns, so a
    note that a step had no column left is of them (:meth:`FeatureCache.note_unused`).
    """
    return hashlib.sha256(f"{elements}/{data_seed}".encode()).hexdigest()[:12]


def prefetch_features(batch: WorkBatch, mirror: str | Path, *, env: RunEnv | None = None) -> list[str]:
    """Copy the feature cache entries the items of a batch can read into ``<mirror>/features``.

    An item reads its entries from the mirror and from nowhere else, so an entry that is not copied here is a
    miss for every item of the run.

    Args:
        batch: The planned items.
        mirror: The run mirror, with the tasks of the batch in it.
        env: Names the feature cache behind the mirror; from the environment when ``None``.

    Returns:
        The paths that were fetched; none without a feature cache behind the mirror.
    """
    env = env or RunEnv.from_environment()
    if env.feature_cache is None or env.feature_cache_mode == "off":
        return []
    mirror = Path(mirror)
    cache = FeatureCache(env.feature_cache, mirror / "features", mode=env.feature_cache_mode)
    steps_of: dict[tuple, tuple] = {}
    tasks: dict[str, Task] = {}
    drawn: dict[tuple, FeatureCache] = {}
    patterns: set[str] = set()
    for item in batch.items:
        method = (item.method, item.config, json.dumps(item.study, sort_keys=True))
        if method not in steps_of:
            steps_of[method] = build(item.method, item.config, item.study).settings.pipeline.features.steps
        if item.task.name not in tasks:
            store = None if item.task.path is not None else mirror / DATA_FOLDER
            tasks[item.task.name] = Task.open(item.task, store=store)
        task = tasks[item.task.name]
        seeds = Seeds.derive(task.seed, item.repeat, item.fold, item.config, item.seed_replicate)
        split = _split_cache(cache, task, item, seeds.data, drawn)
        patterns.update(pattern for _, step in steps_of[method] for pattern in split.patterns(step))
    return cache.prefetch(patterns)


def build_features(
    batch: WorkBatch,
    mirror: str | Path,
    *,
    say: Callable[[str], None] | None = None,
    cells: str | Path | None = None,
) -> list[str]:
    """Compute the feature cache entries the items of a batch can read and store them in ``<mirror>/features``.

    An entry is computed for every cached feature step, per task and outer split of the batch, on the rows the
    feature steps of the item are fitted on (:func:`~tabarena.pipeline.feature_rows`) and on the test rows it
    predicts: the whole test side, or the sample its plan names. The data seed of a split is the same for every
    method and config, so methods whose feature steps are fitted on the same rows share the entries, and so does
    every later run of the same study. An entry that exists is left as it is. An entry stores the seconds its
    step took here, which a run that reads it counts on its clocks: build on the kind of machine the items run on
    (``tabflow features --backend``).

    A step that reads a row encoder (a language model's reading of each row) builds its split entries from the
    encoder's output for the dataset. With ``cells`` that output is computed once per dataset into that folder,
    on every row, and read from there for every split and every later build; without it the encoder runs again
    on the rows of every split. The folder is outside the mirror: a mirror is shipped whole to every worker, and
    no run reads the cells. The Hub commits an encoder declares are fetched into ``<mirror>/hub`` before its first
    row and read from there with the Hub offline (:func:`fetch_encoder_weights` does the fetch alone, for a
    mirror that is shipped to a machine without access to the Hub).

    Args:
        batch: The planned items.
        mirror: The run mirror, with the tasks of the batch in it (:func:`prepare`).
        say: Told one line per task and split that is computed.
        cells: The folder for the output of row encoders, or ``None``.

    Returns:
        The paths that were written, without the files of ``cells``.
    """
    mirror = Path(mirror)
    cache, machine = FeatureCache(None, mirror / "features", cells=cells), Machine.detect()
    pipes: dict[tuple, Pipeline] = {}
    tasks: dict[str, Task] = {}
    splits_done: set[tuple] = set()
    datasets_done: set[tuple] = set()
    written: list[str] = []
    for item in batch.items:
        method = (item.method, item.config, json.dumps(item.study, sort_keys=True))
        if method not in pipes:
            pipes[method] = build(item.method, item.config, item.study).settings.pipeline
        pipe = pipes[method]
        if item.task.name not in tasks:
            store = None if item.task.path is not None else mirror / DATA_FOLDER
            tasks[item.task.name] = Task.open(item.task, store=store)
        task = tasks[item.task.name]
        scopes = {step.scope for _, step in pipe.features.steps if step.cached and step.consumes(task.info)}
        seeds = Seeds.derive(task.seed, item.repeat, item.fold, item.config, item.seed_replicate)
        elements = _steps_elements(pipe)
        sampled = json.dumps(item.test_sample, sort_keys=True)
        split_key = (task.name, item.repeat, item.fold, seeds.data, elements, sampled)
        if not scopes or split_key in splits_done:
            continue
        splits_done.add(split_key)
        bound = cache.bound(
            dataset=task.name,
            data_fp=task.spec.fingerprints.data,
            fit_key=task.fit_key,
            repeat=item.repeat,
            fold=item.fold,
        )
        if say is not None:
            say(f"{task.name} r{item.repeat}_f{item.fold}: {', '.join(sorted(scopes))} steps")
        if (task.name, elements) not in datasets_done:
            datasets_done.add((task.name, elements))
            if scopes & {"value", "row"}:
                written += build_dataset_entries(pipe.features, bound, task.frame(), task.info)
            if bound.cells_folder is not None and any(step.encoder() for _, step in pipe.features.steps):
                build_cell_entries(pipe.features, bound, task.frame(), task.info, say=say, hub=mirror / HUB_FOLDER)
        if "split" in scopes:
            split = task.split(item.repeat, item.fold)
            ctx = _sampler_context(seeds, machine, mirror, task)
            index = split.train_index()
            drawn = pipe.sampler(index, budget=task.info.row_budget, seed=seeds.data, ctx=ctx)
            rows = feature_rows(pipe.sampler, drawn, index.default_rows)[0]
            context = _steps_context(elements, seeds.data)
            test_rows, bound = _test_sample(item, split, seeds.data, bound)
            test = split.test(test_rows)
            written += build_split_entries(pipe.features, bound, split.train(rows), test, context=context)
    return written


def fetch_encoder_weights(batch: WorkBatch, mirror: str | Path) -> dict[str, dict[str, str]]:
    """Fetch the Hub commits the row encoders of a batch's feature steps declare into ``<mirror>/hub``.

    A build of cells does this itself before the first row it encodes. A mirror that is shipped to a machine is
    filled here first, by the account that has access to a gated repository: the machine then reads the mirror
    and asks the Hub for nothing.

    Returns:
        The fetched files with their sha256, by ``repo@commit``.
    """
    methods = sorted({(i.method, i.config, json.dumps(i.study, sort_keys=True)) for i in batch.items})
    pipes = [build(name, config, json.loads(study)).settings.pipeline for name, config, study in methods]
    encoders = [step.encoder() for pipe in pipes for _, step in pipe.features.steps if step.encoder() is not None]
    declared = {(w.repo, w.commit): w for encoder in encoders for w in encoder.weights()}
    return fetch_weights(declared.values(), Path(mirror) / HUB_FOLDER)


def stage(
    item: WorkItem, mirror: str | Path, local: str | Path | None = None, *, out: str | Path | None = None
) -> RunEnv:
    """Copy the task of one item from the run mirror to local disk, and name the folders of the item's run.

    Args:
        item: The work item.
        mirror: The run mirror.
        local: A folder on the worker's disk; the mirror is read in place when ``None``.
        out: Where the item's results go; ``<mirror>/results`` when ``None``.

    Returns:
        The environment to run the item in.
    """
    mirror = Path(mirror)
    out = mirror / "results" if out is None else Path(out)
    if local is None or item.task.path is not None:
        return RunEnv(out=out, mirror=mirror)
    from data_foundry.release import get_release

    local = Path(local)
    get_release(item.task.release, store=mirror / DATA_FOLDER).mirror(local / DATA_FOLDER, datasets=[item.task.name])
    return RunEnv(
        out=out,
        mirror=local,
        scratch=local / "scratch",
        feature_cache=str(mirror / "features"),
        hub=mirror / HUB_FOLDER,
    )


ItemStatus = Literal["done", "running", "stale", "failed", "missing"]


def item_status(
    item: WorkItem, store: str | Path | Callable[[str], str | None], *, now: float | None = None
) -> ItemStatus:
    """What the results folder ``store`` says about an item.

    ``done`` and ``failed`` come from its record. Without a record, a heartbeat younger than five minutes
    means ``running`` and an older one ``stale``: the item died without a word, and the launcher writes its
    failure record.

    Args:
        item: The work item.
        store: The results folder, or a function that reads a file of it by its path below the folder and
            returns ``None`` for a file that does not exist (a results folder on object storage).
        now: The time to judge the heartbeat at, in seconds since the epoch; this moment when ``None``.
    """
    read = store if callable(store) else _reader(Path(store))
    folder = f"{item.method}/{item.key}"
    record = read(f"{folder}/{RECORD_FILE}")
    if record is not None:
        return "done" if RunRecord.model_validate_json(record).status == "ok" else "failed"
    try:
        beat = json.loads(read(f"{folder}/{HEARTBEAT_FILE}") or "null")
    except ValueError:
        beat = None
    if beat is None:
        return "missing"
    now = time.time() if now is None else now
    return "running" if now - float(beat.get("time", 0.0)) < STALE_S else "stale"


def _reader(folder: Path) -> Callable[[str], str | None]:
    def read(relative: str) -> str | None:
        try:
            return (folder / relative).read_text()
        except OSError:
            return None

    return read


def record_failure(
    item: WorkItem, exit_cause: str, returncode: int, log: str, *, store: str | Path | None = None
) -> FailureRecord:
    """Write the failure record of an item that ended without one: the launcher's side.

    Args:
        item: The work item.
        exit_cause: Why it ended (``hard_kill_timeout``, ``oom_host``, ``preempted``, ``infra``, ``signal``, ...).
        returncode: The exit code of the item's process.
        log: The end of the item's log.
        store: The results folder; from the environment when ``None``.

    Returns:
        The failure record. The stage, the progress, the dataset build and the lock of the environment come
        from the item's last heartbeat. An item that ended before its first heartbeat names no build.
    """
    env = RunEnv(out=Path(store)) if store is not None else RunEnv.from_environment()
    folder = env.item_dir(item.method, item.key)
    beat = read_heartbeat(folder) or {}
    open_phases = beat.get("open") or []
    stage_name = open_phases[-1]["phase"] if open_phases else "setup"
    exception = {"type": f"exit:{returncode}", "message": log[-2_000:], "frame": "", "raised_by": "launcher"}
    failure = FailureRecord(
        exit_cause=exit_cause,
        stage=stage_name,
        exception=exception,
        progress=beat.get("progress") or {},
        budget_use={
            "budget": item.to_dict()["budget"],
            "parts": beat.get("parts") or {},
            "charged": beat.get("charged") or {},
            "peak_memory_gb": beat.get("peak_memory_gb"),
            "open": open_phases,
        },
    )
    failure.signature = FailureRecord.sign(exit_cause, stage_name, exception)
    record = RunRecord(
        status="failed",
        failure=failure,
        item=ItemKey(
            method=item.method,
            method_version=method_version(item.method),
            config=item.config,
            dataset=item.task.name,
            fit_key=beat.get("fit_key") or "",
            repeat=item.repeat,
            fold=item.fold,
            seed_replicate=item.seed_replicate,
            attempt=item.attempt,
            study=item.study_name,
            fallback=item.fallback,
        ),
        method=MethodRef(model_type=item.method),
        pipeline={},
        seeds=Seeds(data=-1, model=-1, refit=-1, replicate=item.seed_replicate),
        versions=Versions(lock_hash=beat.get("lock_hash") or "", certificate=item.certificate),
    )
    write_json(folder / RECORD_FILE, record.model_dump_json(indent=1))
    return failure


__all__ = [
    "HEARTBEAT_FILE",
    "RECORD_FILE",
    "item_status",
    "open_split",
    "prepare",
    "record_failure",
    "run_item",
    "stage",
]
