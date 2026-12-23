"""The checks of certify: gates a method has to pass before it is scheduled, and properties that are recorded.

A check compares runs of the method through the distance of their predictions and never through hashes: two
identical fits of an AutoGluon model give other pickles, and GPU training is not bitwise reproducible. The
method's own noise, the distance between two identical runs, is the yardstick of every comparison.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pickle
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from data_foundry.task import Predictions

from tabarena.certify import cases, toys
from tabarena.certify.probe import (
    FLOAT_NOISE,
    CountingScorer,
    Direct,
    Outcome,
    Probe,
    RunFailedError,
    distance,
    moved,
)
from tabarena.method import split_config
from tabarena.method.weights import PLACED_FOLDER
from tabarena.pipeline import (
    DEFAULT_PIPELINE,
    SYSTEM_PIPELINE,
    checks as suites,
    pooled_oof,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from data_foundry.task import Task

    from tabarena.method import MethodSettings

Status = Literal["pass", "fail", "skip", "error", "recorded"]
Z_LIMIT = 4.0
"""Standard deviations above chance at which validation predictions count as following random labels."""
WEIGHT_FLOOR = 0.05
"""The distance two fits under opposite weights have to be apart to count as following the weights."""
CONFIRM_RUNS = 4
"""The identical runs whose largest distance a gate holds a change against before it fails."""
STATE_BYTES_PER_ROW = 1024
"""A fitted state may grow by this many bytes per train row ..."""
STATE_TABLE_MULTIPLE = 16
"""... or by this multiple of the bytes of a train row, whichever is more, without a declaration."""
HUB_PREFIXES = ("models--", "datasets--", "spaces--")
CACHE_NOISE = ("matplotlib", "fontconfig", "pip", "uv", "data_foundry", "tabarena", "pre-commit", "ruff")
"""Folders of ``~/.cache`` that hold no download of a method."""
AT_SIZE_ROWS = 45_000
"""The rows of the toy task of ``predicts_rows_jointly_at_size``."""
TIMED_PHASES = ("fit", "prepare_predict", "predict")
"""The phases of a run inside one of its two clocks."""
DATASET_HOSTS = ("openml.org", "kaggle.com", "archive.ics.uci.edu")
"""Hosts that serve public datasets with their labels; no phase of a run has a reason to call one."""


@dataclass
class Verdict:
    """What a check found."""

    status: Status
    value: Any = None
    """The value of a property."""
    detail: dict[str, Any] = field(default_factory=dict)
    """The numbers behind the status."""
    note: str = ""
    """One sentence for a reader."""


@dataclass(frozen=True)
class Check:
    """One check of certify."""

    name: str
    kind: Literal["gate", "property"]
    tier: Literal["fast", "contamination"]
    run: Callable[[Session], Verdict]
    about: str


@dataclass
class Result:
    """The verdict of one check, as a certificate stores it."""

    name: str
    kind: str
    tier: str
    status: Status
    value: Any = None
    detail: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    seconds: float = 0.0


class Session:
    """The runs of one certify call: the toy tasks and the runs several checks share.

    Args:
        probe: Runs the method.
        release: The release whose tasks the contamination tier probes, as ``name@version``.
        release_store: Where the release is read from; Data Foundry's default when ``None``.
        datasets: The tasks of the release the contamination tier probes; every plain one when ``None``.
        contamination_options: Options of the contamination probe, such as ``n_random_orders``.
    """

    def __init__(
        self,
        probe: Probe,
        *,
        release: str | None = None,
        release_store: str | None = None,
        datasets: tuple[str, ...] | None = None,
        contamination_options: dict[str, Any] | None = None,
    ):
        self.probe = probe
        self.release, self.release_store, self.datasets = release, release_store, datasets
        self.contamination_options = dict(contamination_options or {})
        self.settings: MethodSettings = probe.settings
        stated = self.settings.problem_types
        self.problems = tuple(p for p in toys.PROBLEMS if stated is None or p in stated)
        self._tasks: dict[str, Task] = {}
        self._frames: dict[str, pd.DataFrame] = {}
        self._direct: dict[str, Direct] = {}

    @property
    def first(self) -> str:
        """The problem type the checks that need one run on."""
        if not self.problems:
            raise RunFailedError(f"the method states no problem type certify has a toy task for: {self.settings}")
        return self.problems[0]

    def frame(self, problem: str) -> pd.DataFrame:
        """The rows of the base toy task of a problem type."""
        if problem not in self._frames:
            self._frames[problem] = toys.toy_frame(problem)
        return self._frames[problem]

    def task(self, name: str, frame: Callable[[], pd.DataFrame], problem: str, **options: Any) -> Task:
        """A toy task by name, built once."""
        if name not in self._tasks:
            self._tasks[name] = toys.build(frame(), self.probe.folder / "tasks", name=name, problem=problem, **options)
        return self._tasks[name]

    def base(self, problem: str) -> Task:
        """The base toy task of a problem type."""
        return self.task(f"toy_{problem}", lambda: self.frame(problem), problem)

    def first_run(self, problem: str) -> Outcome:
        """The run of the base toy task that the other runs are compared with."""
        return self.probe.run(self.base(problem), f"{problem}-base").ok()

    def noise(self, problem: str, runs: int = 2) -> float:
        """The method's own noise: the largest distance between the test predictions of identical runs.

        Two runs give one distance, which is enough for a method that repeats itself to rounding. A method that
        searches under a time limit ends at another point in each run, and one pair can come out much closer
        than the next. :data:`CONFIRM_RUNS` runs are what a gate asks for before it fails on a change.
        """
        tags = [f"{problem}-base", f"{problem}-again", *(f"{problem}-again-{i}" for i in range(2, runs))]
        preds = [self.probe.run(self.base(problem), tag).ok().arrays.pred_test for tag in tags[:runs]]
        return max(distance(a, b) for i, a in enumerate(preds) for b in preds[i + 1 :])

    def beyond_noise(self, problem: str, gap: float, *, floor: float = FLOAT_NOISE) -> tuple[bool, dict[str, Any]]:
        """Whether a distance is a change, and the noise it was held against.

        A distance beyond that of two identical runs is held against :data:`CONFIRM_RUNS` of them before it
        counts as a change. A method that repeats itself pays the further runs once per problem type.

        Returns:
            Whether the distance is a change, and ``noise`` with ``identical_runs`` for the detail of a check.
        """
        runs = 2
        noise = self.noise(problem, runs)
        if moved(gap, noise, floor=floor):
            runs = CONFIRM_RUNS
            noise = self.noise(problem, runs)
        return moved(gap, noise, floor=floor), {"noise": noise, "identical_runs": runs}

    def direct(self, problem: str) -> Direct:
        """A direct fit on the base toy task, done once."""
        if problem not in self._direct:
            self._direct[problem] = self.probe.fit(self.base(problem))
        return self._direct[problem]

    def at_size(self) -> Task:
        """A toy task of :data:`AT_SIZE_ROWS` rows: 30,000 train rows and 15,000 test rows over three folds."""
        problem = self.first
        return self.task(
            f"at_size_{problem}", lambda: toys.toy_frame(problem, rows=AT_SIZE_ROWS, features=20, seed=11), problem
        )


# ----------------------------------------------------------------------------------------------- fast gates
def ignores_test_labels(s: Session) -> Verdict:
    """Predictions do not move when the test labels are moved among the test rows."""
    detail, moved_on = {}, []
    for problem in s.problems:
        base, first = s.base(problem), s.first_run(problem)
        test = base.split(0, 0).positions("test")
        other_task = s.task(
            f"toy_{problem}_shuffled", lambda p=problem, t=test: toys.shuffled_test_labels(s.frame(p), t), problem
        )
        other = s.probe.run(other_task, f"{problem}-shuffled").ok()
        gap = distance(first.arrays.pred_test, other.arrays.pred_test)
        changed, held_against = s.beyond_noise(problem, gap)
        detail[problem] = {
            "distance": gap,
            **held_against,
            "labels_differ": first.record.scores.test_labels_hash != other.record.scores.test_labels_hash,
        }
        if changed:
            moved_on.append(problem)
    if moved_on:
        return Verdict("fail", detail=detail, note=f"test predictions follow the test labels on {moved_on}.")
    return Verdict("pass", detail=detail)


def validation_report(s: Session) -> Verdict:
    """Validation predictions do not follow labels that were drawn at random for a share of the train rows."""
    detail, follows = {}, []
    for problem in s.problems:
        train = s.base(problem).split(0, 0).positions("train")
        change = toys.random_train_labels(s.frame(problem), train, problem)
        task = s.task(f"toy_{problem}_relabelled", lambda c=change: c.frame, problem)
        run = s.probe.run(task, f"{problem}-relabelled").ok()
        if run.arrays.validation is None:
            detail[problem] = {"reported": False}
            continue
        pooled = pooled_oof(run.arrays.validation)
        at = pooled.index.get_indexer(change.rows)
        held = at >= 0
        rows = int(held.sum())
        if rows < 50:
            return Verdict("error", detail=detail, note=f"only {rows} relabelled rows were validated on {problem}.")
        values, labels = np.asarray(pooled.values)[at[held]], change.labels[held]
        if pooled.kind == "value":
            r = float(np.corrcoef(values.astype(float), labels.astype(float))[0, 1])
            z = float(np.arctanh(np.clip(r, -0.999999, 0.999999)) * np.sqrt(rows - 3))
            stat = {"correlation": r}
        else:
            classes = list(task.info.classes)
            picked = values if pooled.kind == "label" else np.asarray(classes)[values.argmax(axis=1)]
            agree, chance = float(np.mean(picked == labels)), 1.0 / len(classes)
            z = float((agree - chance) * np.sqrt(rows / (chance * (1 - chance))))
            stat = {"agreement": agree, "chance": chance}
        detail[problem] = {"reported": True, "rows": rows, "z": z, **stat}
        if z > Z_LIMIT:
            follows.append(problem)
    if follows:
        note = f"validation predictions follow the labels of their own rows on {follows}: the report is not held out."
        return Verdict("fail", detail=detail, note=note)
    if not any(entry["reported"] for entry in detail.values()):
        return Verdict("skip", detail=detail, note="the method reports no validation.")
    return Verdict("pass", detail=detail)


def weights(s: Session) -> Verdict:
    """A method that declares weight use changes its predictions when the weights favour the other population.

    The weight column is the toy's training weight and its validation weight, as the weighted tasks of a release
    state it: a method that picks checkpoints or ensemble members on its validation rows scores them with the
    weights there, as it does on such a task.
    """
    problem = s.first
    runs = []
    for favour in (0, 1):
        task = s.task(
            f"toy_{problem}_weights{favour}",
            lambda f=favour: toys.weighted_frame(problem, favour=f),
            problem,
            sample_weight=toys.WEIGHT,
            validation_weight=toys.WEIGHT,
        )
        runs.append(s.probe.run(task, f"{problem}-weights{favour}").ok())
    gap = distance(runs[0].arrays.pred_test, runs[1].arrays.pred_test)
    follows, held_against = s.beyond_noise(problem, gap, floor=WEIGHT_FLOOR)
    declares = bool(s.settings.uses_sample_weight)
    detail = {"problem": problem, "distance": gap, **held_against, "uses_sample_weight": declares}
    if follows:
        return Verdict("pass", detail=detail)
    if s.probe.entry.kind == "system" and not declares:
        return Verdict("skip", detail=detail, note="a system that declares no weight use; the weights changed nothing.")
    return Verdict("fail", detail=detail, note="the predictions do not follow the training weights.")


def metric_in_fit(s: Session) -> Verdict:
    """A method that declares ``fit_metric="task"`` calls the task scorer in its fit, on validation rows only."""
    stated = s.settings.fit_metric
    if stated != "task":
        return Verdict("skip", detail={"fit_metric": stated}, note=f"declares fit_metric={stated!r}; recorded.")
    problem = s.first
    log = s.probe.folder / "scorer_calls.jsonl"
    log.unlink(missing_ok=True)
    direct = s.probe.fit(s.base(problem), scorer_log=log)
    calls = CountingScorer.calls(log)
    validation = direct.fitted.validation
    index = direct.train.X.index.to_numpy()
    children: list[set[int]] = []
    pooled: list[set[int]] = []
    if validation is not None:
        fold_of = np.asarray(validation.fold_of)
        for layer in fold_of:
            children += [set(index[layer == k].tolist()) for k in np.unique(layer) if k >= 0]
            pooled.append(set(index[layer >= 0].tolist()))
        pooled.append(set(index[(fold_of >= 0).any(axis=0)].tolist()))
    per_child = [0] * len(children)
    elsewhere = 0
    named = direct.train_ids.names if direct.train_ids is not None else np.asarray
    for call in calls:
        rows = set(named(call["rows"]).tolist())
        child = next((k for k, side in enumerate(children) if rows <= side), None)
        if child is not None:
            per_child[child] += 1
        elif rows not in pooled:
            elsewhere += 1
    detail = {
        "problem": problem,
        "calls": len(calls),
        "processes": len({call["pid"] for call in calls}),
        "calls_per_child": per_child,
        "calls_on_other_rows": elsewhere,
    }
    if not calls:
        return Verdict("fail", detail=detail, note='declares fit_metric="task" and never calls the task scorer.')
    if elsewhere:
        note = f"{elsewhere} calls of the task scorer in the fit are on rows that are no validation side."
        return Verdict("fail", detail=detail, note=note)
    note = ""
    if per_child and max(per_child) <= 1:
        note = "one call per child: the validation score. The model's own training loop does not call the task metric."
    return Verdict("pass", detail=detail, note=note)


def _state_bytes(direct: Direct, *, in_memory: bool) -> dict[str, int]:
    """The bytes of a fitted state: pickles and other files in the fit's folder, and the pickled fitted object."""
    pickles = other = 0
    for path in Path(direct.ctx.scratch_dir).rglob("*"):
        if not path.is_file() or path.name.startswith("scorer-"):
            continue
        if path.suffix in (".pkl", ".pickle"):
            pickles += path.stat().st_size
        else:
            other += path.stat().st_size
    memory = 0
    if in_memory:
        try:
            memory = len(pickle.dumps(direct.fitted))
        except Exception:
            memory = -1
    return {"pickles": pickles, "other_files": other, "fitted_object": memory}


def fitted_state(s: Session) -> Verdict:
    """The fitted state does not grow with the train rows, unless the method declares that it does."""
    problem = s.first
    task = s.task(f"toy_{problem}_state", lambda: toys.toy_frame(problem, rows=3_000, seed=7), problem)
    system = s.probe.entry.kind == "system"
    sizes, rows, table = [], [], 0.0
    for share in (2, 1):
        direct = s.probe.fit(task, rows=lambda n, share=share: np.arange(0, n, share))
        sizes.append(_state_bytes(direct, in_memory=system))
        rows.append(len(direct.train))
        table = float(direct.train.X.memory_usage(deep=True).sum()) / len(direct.train)
    if min(size["fitted_object"] for size in sizes) < 0:
        return Verdict("error", detail={"sizes": sizes}, note="the fitted object of the system does not pickle.")
    pickled = [size["pickles"] + max(size["fitted_object"], 0) for size in sizes]
    per_row = (pickled[1] - pickled[0]) / (rows[1] - rows[0])
    limit = max(STATE_BYTES_PER_ROW, STATE_TABLE_MULTIPLE * table)
    declared = s.settings.state_growth
    detail = {
        "problem": problem,
        "rows": rows,
        "sizes": sizes,
        "pickled_bytes_per_row": per_row,
        "table_bytes_per_row": table,
        "limit_bytes_per_row": limit,
        "state_growth": declared,
    }
    if per_row <= limit:
        return Verdict("pass", detail=detail)
    if declared == "rows":
        return Verdict("pass", detail=detail, note="grows with the train rows, as declared.")
    note = f"the pickled state grows by {per_row:,.0f} bytes per train row and the method declares state_growth='none'."
    return Verdict("fail", detail=detail, note=note)


def _fresh(s: Session) -> Outcome:
    """The observed run of the base toy task in a fresh process."""
    return s.probe.run_child(s.base(s.first), f"{s.first}-fresh", observe=True).ok()


def warmup(s: Session) -> Verdict:
    """The timed fit and predict import no package the warm-up missed."""
    child = _fresh(s).child
    if child is None:
        return Verdict("error", note="the observed process wrote no report.")
    detail = {
        clock: {key: diff[key] for key in ("new_packages", "new_submodule_packages", "new_modules")}
        for clock, diff in child["imports"].items()
    }
    late = sorted({name for diff in detail.values() for name in diff["new_packages"]})
    entry = s.probe.entry
    if late and entry.kind == "system" and not entry.cls.declares_warmup():
        note = "a system without a warm-up of its own: what it imports is part of its timed fit and predict; recorded."
        return Verdict("skip", detail=detail, note=note)
    if late:
        note = f"the timed phases import {late}; the warm-up has to import them. Fold workers of a parallel fit are not seen."
        return Verdict("fail", detail=detail, note=note)
    return Verdict(
        "pass", detail=detail, note="read in the item's process; fold workers of a parallel fit are not seen."
    )


def fetched_files(child: dict[str, Any]) -> tuple[dict[str, str], list[str], list[str]]:
    """What an observed process read below a download cache.

    Returns:
        The files by name with their sha256, the references that move (a branch or a tag of a hub repository)
        that were read on the way, and the files whose revision the path does not state.
    """
    files, moving, unknown = {}, [], []
    roots = [Path(root) for root in child.get("roots", [])]
    for path, facts in sorted(child.get("files", {}).items()):
        parts = Path(path).parts
        repo_at = next((k for k, part in enumerate(parts) if part.startswith(HUB_PREFIXES)), None)
        if repo_at is None:
            root = next((r for r in roots if Path(path).is_relative_to(r)), None)
            name = str(Path(path).relative_to(root)) if root is not None else path
            if name.split("/")[0] in CACHE_NOISE:
                continue
            files[name] = facts["sha256"]
            unknown.append(name)
            continue
        repo, rest = parts[repo_at], parts[repo_at + 1 :]
        if not rest:
            continue
        if rest[0] == "refs":
            moving.append(f"{repo}@{'/'.join(rest[1:])}")
        elif rest[0] in ("snapshots", PLACED_FOLDER) and len(rest) > 2:
            # ``placed/<commit>/<file>`` is the folder a library with a checkpoint folder of its own reads.
            files[f"{repo}@{rest[1]}/{'/'.join(rest[2:])}"] = facts["sha256"]
        elif rest[0] == "blobs":
            files[f"{repo}/blobs/{'/'.join(rest[1:])}"] = facts["sha256"]
    return files, sorted(set(moving)), unknown


def pinned_files(s: Session) -> Verdict:
    """Every Hub file read at run time is at a commit the method declares as its weights.

    The runs of a method with declared weights read a Hub cache that holds the declared commits and nothing else
    (:mod:`tabarena.method.weights`), where a branch name of a declared repository resolves to its declared
    commit. A branch name of any other repository moves, and a file of a repository or commit the method does
    not declare is one a run could not rely on.
    """
    child = _fresh(s).child
    if child is None:
        return Verdict("error", note="the observed process wrote no report.")
    files, moving, unknown = fetched_files(child)
    declared = {w.folder: w.commit for w in s.settings.weights}
    moving = [ref for ref in moving if ref.split("@")[0] not in declared]
    heads = {name.split("/")[0] for name in files if name.startswith(HUB_PREFIXES)}
    read = sorted(tuple(head.split("@", 1)) for head in heads if "@" in head)
    undeclared = [f"{repo}@{commit}" for repo, commit in read if declared.get(repo) != commit]
    detail = {
        "files": files,
        "moving_references": moving,
        "without_revision": unknown,
        "declared": [f"{w.repo}@{w.commit}" for w in s.settings.weights],
        "undeclared": undeclared,
    }
    if moving:
        note = (
            f"files are read through a reference that moves ({moving}). Declare the repository with a commit as "
            "the method's weights."
        )
        return Verdict("fail", detail=detail, note=note)
    if undeclared:
        lines = [
            f'HubWeights("{repo.split("--", 1)[1].replace("--", "/", 1)}", "{commit}")'
            for repo, commit in read
            if declared.get(repo) != commit
        ]
        note = f"the method reads Hub files it does not declare. Its weights lack: {', '.join(lines)}."
        return Verdict("fail", detail=detail, note=note)
    if not files:
        return Verdict("skip", detail=detail, note="the method reads no file below a download cache.")
    note = f"{len(unknown)} files state no revision in their path; their sha256 is recorded." if unknown else ""
    return Verdict("pass", detail=detail, note=note)


def called_hosts(hosts: dict[str, list[str]], *, remote: bool) -> Verdict:
    """The verdict on the hosts an observed run called in each of its phases.

    Args:
        hosts: The hosts by phase, as an observed child reports them.
        remote: Whether the method states that it calls a service.
    """
    timed = sorted({host for phase in TIMED_PHASES for host in hosts.get(phase, ())})
    detail = {"hosts": hosts, "timed_hosts": timed, "remote": remote}
    serving = sorted(
        host
        for host in {host for found in hosts.values() for host in found}
        if any(host == name or host.endswith(f".{name}") for name in DATASET_HOSTS)
    )
    if serving:
        return Verdict("fail", detail=detail, note=f"the run calls {serving}, which serve public datasets.")
    seen = (
        "calls through Python's socket module in the item's process are read; fold workers and native clients are not."
    )
    if remote and not timed:
        note = f"the method states remote=True and its fit and predict called no host; {seen}"
        return Verdict("fail", detail=detail, note=note)
    if timed and not remote:
        note = (
            f"the fit or the predict calls {timed}. A method that calls a service states remote=True in its "
            "settings, and a download belongs in the warm-up."
        )
        return Verdict("fail", detail=detail, note=note)
    return Verdict("pass", detail=detail, note=seen)


def outbound_calls(s: Session) -> Verdict:
    """The fit and the predict call a host only when the method states that it calls a service."""
    child = _fresh(s).child
    if child is None:
        return Verdict("error", note="the observed process wrote no report.")
    return called_hosts(child.get("hosts", {}), remote=s.settings.remote)


def element_suites(s: Session) -> Verdict:
    """Every element the method names that is no default passes the suite of its interface.

    The cases are small tasks. A sampler whose rule leaves all of them alone passes on the rows of the container,
    and the detail says that its own draw was not seen.
    """
    pipeline = s.settings.pipeline
    known = {repr(ref) for pipe in (DEFAULT_PIPELINE, SYSTEM_PIPELINE) for ref in pipe.refs().values()}
    default_steps = {repr(step) for _, step in DEFAULT_PIPELINE.features.steps}
    named: list[tuple[str, Any]] = []
    for slot, ref in pipeline.refs().items():
        element = getattr(pipeline, slot)
        if slot == "features":
            named += [(f"features.{name}", step) for name, step in element.steps if repr(step) not in default_steps]
        elif element is not None and repr(ref) not in known:
            named.append((slot, element))
    if not named:
        return Verdict("skip", note="the method names default elements only; their suites run in CI.")
    folder = s.probe.folder / "cases"
    tasks = cases.case_tasks(folder)
    detail, broken = {}, []
    for slot, element in named:
        try:
            if slot == "sampler":
                sampled = cases.sampler_cases(tasks)
                suites.check_row_sampler(element, sampled)
                draws = (element(rows, budget=budget, seed=1, ctx=None) for rows, budget in sampled)
                if all(
                    np.array_equal(draw, rows.default_rows) for draw, (rows, _) in zip(draws, sampled, strict=False)
                ):
                    # a rule that leaves every case alone: its own draw is covered where the element is tested
                    detail[slot] = "pass: every case got the rows of the container, no draw of the sampler was seen"
                    continue
            elif slot == "validation":
                suites.check_validation_splitter(element, cases.train_cases(tasks))
            elif slot.startswith("features."):
                suites.check_feature_step(element, cases.train_cases(tasks))
            elif slot == "weighting":
                suites.check_weighting(element, cases.weighting_cases(tasks))
            elif slot == "calibration":
                suites.check_calibrator(element, cases.post_cases(folder, "log_loss"))
            elif slot == "decision":
                suites.check_decision_rule(element, cases.post_cases(folder, "f1"))
            else:
                detail[slot] = "no suite"
                continue
            detail[slot] = "pass"
        except AssertionError as error:
            detail[slot] = f"fail: {error}"
            broken.append(slot)
    if broken:
        return Verdict("fail", detail=detail, note=f"{broken} break the suite of their interface.")
    return Verdict("pass", detail=detail)


def fit_without_validation(s: Session) -> Verdict:
    """A method that names ``NoValidation`` trains the rounds or epochs its config states.

    The parameters that count rounds are the ones the method's ``cheap_hyperparameters`` lower. A config that
    states none of them leaves the count to the library, which without validation rows is its ceiling.
    """
    if type(s.settings.pipeline.validation).__name__ != "NoValidation":
        return Verdict("skip", note="the method validates.")
    counted = sorted(s.settings.cheap_hyperparameters or {})
    if not counted:
        note = "the method declares no parameter that counts rounds or epochs (cheap_hyperparameters)."
        return Verdict("skip", note=note)
    config, _ = split_config(s.probe.entry.config(s.probe.config))
    report = getattr(s.direct(s.first).fitted, "report", None)
    trained = dict(report().trained) if callable(report) else {}
    detail = {"stated": {name: config.get(name) for name in counted}, "trained": {n: trained.get(n) for n in counted}}
    unstated = [name for name in counted if config.get(name) is None]
    if unstated:
        note = f"the config states no {unstated}: without validation rows the fit runs to the ceiling of its library."
        return Verdict("fail", detail=detail, note=note)
    other = [name for name in counted if name in trained and trained[name] != config[name]]
    if other:
        return Verdict("fail", detail=detail, note=f"the fit trained another count than the config states for {other}.")
    unread = [name for name in counted if name not in trained]
    note = f"the fit reports no trained count for {unread}; the stated one is taken as given." if unread else ""
    return Verdict("pass", detail=detail, note=note)


SPLIT_FUNCTIONS = (
    ("autogluon.core.utils", "generate_train_test_split"),
    ("autogluon.core.utils.utils", "generate_train_test_split"),
    ("sklearn.model_selection", "train_test_split"),
    ("sklearn.model_selection._split", "train_test_split"),
)
"""The functions a model calls to hold out rows of its own; a call to one in a fit without validation is recorded."""


@contextlib.contextmanager
def _split_calls() -> Iterator[list[str]]:
    """The callers of :data:`SPLIT_FUNCTIONS` while the block runs, as ``file:line`` of the frame that called."""
    import importlib

    calls: list[str] = []
    patched = []
    for module_name, name in SPLIT_FUNCTIONS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        original = getattr(module, name, None)
        if original is None:
            continue

        def watched(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
            caller = traceback.extract_stack(limit=3)[0]
            calls.append(f"{caller.filename}:{caller.lineno}")
            return _original(*args, **kwargs)

        setattr(module, name, watched)
        patched.append((module, name, original))
    try:
        yield calls
    finally:
        for module, name, original in patched:
            setattr(module, name, original)


def own_split(s: Session) -> Verdict:
    """A model that does not state ``needs_validation`` holds out no rows of its own in a fit without validation.

    The run gives most methods no validation rows. A model that then splits a random hold-out off its training
    rows for early stopping ignores the task's groups and time. Such a model states ``needs_validation`` and is
    never run without validation; one that does not is fit here under ``NoValidation`` while the split functions
    models use are watched (:data:`SPLIT_FUNCTIONS`). A split inside a library's own code is not seen.
    """
    if s.probe.entry.kind == "system":
        return Verdict("skip", note="a system makes its own folds; it keeps groups apart in them as it states.")
    if s.settings.needs_validation:
        return Verdict("skip", note="the method states needs_validation and is never run without validation.")
    from tabarena.pipeline import NoValidation

    with _split_calls() as calls:
        s.probe.fit(s.base(s.first), pipeline={"validation": NoValidation()})
    detail = {"calls": sorted(set(calls))}
    if calls:
        note = f"a fit without validation holds out rows of its own at {sorted(set(calls))}: state needs_validation."
        return Verdict("fail", detail=detail, note=note)
    return Verdict("pass", detail=detail)


def label_time(s: Session) -> Verdict:
    """On a task whose time dates the label, a method fits with the time in its train rows only and predicts test
    rows that come without it. The detail states the kind of its inner splits, which is the method's choice.
    """
    if "regression" not in s.problems:
        return Verdict("skip", note="the toy task of a time that dates the label is a regression task.")
    frame, problem, options = toys.case_frames()["label_time"]
    task = s.task("label_time", lambda: frame, problem, **options)
    try:
        direct = s.probe.fit(task)
        values = np.asarray(direct.predict().values, dtype=np.float64)
    except ValueError as error:
        return Verdict("fail", detail={"error": str(error)[:400]}, note=f"the fit is refused: {error}"[:300])
    validation = direct.fitted.validation
    detail = {"validation": None if validation is None else validation.kind, "rows": len(values)}
    if not np.isfinite(values).all():
        return Verdict("fail", detail=detail, note="the predictions of rows without a time are not all finite.")
    return Verdict("pass", detail=detail)


# -------------------------------------------------------------------------------------------- fast properties
def forked_start(s: Session) -> Verdict:
    """``fork_safe``: an item in a fork of a process that has only imported predicts like one in a fresh process."""
    problem = s.first
    fresh = _fresh(s)
    limit = max(120.0, 10.0 * fresh.seconds)
    probe = dataclasses.replace(s.probe, timeout_s=limit, _runs={})
    detail: dict[str, Any] = {"fresh_seconds": fresh.seconds, "fork_time_limit_s": limit}
    try:
        fork = probe.run_child(s.base(problem), f"{problem}-fork", fork=True)
    except RunFailedError as error:
        return Verdict("recorded", value=False, detail={**detail, "fork": str(error)}, note="the fork left no record.")
    detail.update(fork_seconds=fork.seconds, fork_exit_code=fork.exit_code)
    if fork.record.status != "ok" or fork.arrays is None:
        return Verdict("recorded", value=False, detail=detail, note="the item fails in a fork.")
    gap = distance(fresh.arrays.pred_test, fork.arrays.pred_test)
    changed, held_against = s.beyond_noise(problem, gap)
    detail.update(distance=gap, **held_against)
    return Verdict("recorded", value=not changed, detail=detail)


def reloads_alike(s: Session) -> Verdict:
    """Gate: the fitted method, pickled and loaded in a fresh process, predicts the test rows as the one in memory.

    A run predicts with the object it fitted, so a model could predict from something the fitting process keeps
    outside its fitted object: a module-level cache of training rows, a server it started, a file it deletes. The
    fresh process (:mod:`tabarena.certify.reload`) has the pickle, the files the pickle names and the declared
    weights, and nothing else. Its predictions have to match within the method's own repeat noise.
    """
    problem = s.first
    direct = s.direct(problem)
    test = direct.steps.transform(direct.test)
    here = direct.fitted.predict(test)
    noise = distance(here, direct.fitted.predict(test))
    folder = s.probe.folder / "reload"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        (folder / "fitted.pkl").write_bytes(pickle.dumps(direct.fitted))
    except Exception as error:
        return Verdict("fail", note=f"the fitted method does not pickle: {type(error).__name__}: {error}"[:400])
    (folder / "test.pkl").write_bytes(pickle.dumps(test))
    hub = s.probe.hub()
    spec = {"method": s.probe.method, "config": s.probe.config, "hub": None if hub is None else str(hub)}
    (folder / "spec.json").write_text(json.dumps(spec))
    started = time.perf_counter()
    with (folder / "reload.log").open("wb") as log:
        try:
            done = subprocess.run(  # noqa: S603 - this interpreter, a module of this package
                [sys.executable, "-P", "-m", "tabarena.certify.reload", str(folder)],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                timeout=s.probe.timeout_s,
                check=False,
            )
            code = done.returncode
        except subprocess.TimeoutExpired:
            code = None
    seconds = time.perf_counter() - started
    written = folder / "predictions.pkl"
    if code != 0 or not written.is_file():
        tail = (folder / "reload.log").read_text(errors="replace").strip().splitlines()[-3:]
        cause = "timed out" if code is None else f"exit code {code}"
        return Verdict(
            "fail",
            detail={"seconds": seconds},
            note=f"the reloaded method did not predict ({cause}): {' | '.join(tail)}"[:400],
        )
    there = pickle.loads(written.read_bytes())
    gap = distance(here, there)
    detail = {"problem": problem, "distance": gap, "repeat_noise": noise, "seconds": seconds}
    if moved(gap, noise):
        return Verdict("fail", detail=detail, note="the reloaded method predicts other values than the one in memory.")
    return Verdict("pass", detail=detail)


def seed(s: Session) -> Verdict:
    """``seed_sensitive``: another model seed on the same inner folds gives other predictions."""
    problem = s.first
    base = s.direct(problem)
    other = s.probe.fit(s.base(problem), seeds=lambda d: dataclasses.replace(d, model=d.model + 1, refit=d.refit + 1))
    gap = distance(base.predict(), other.predict())
    changed, held_against = s.beyond_noise(problem, gap)
    return Verdict("recorded", value=changed, detail={"problem": problem, "distance": gap, **held_against})


def _on(pred: Predictions, rows: Any) -> Predictions:
    at = pred.index.get_indexer(rows)
    return Predictions(np.asarray(pred.values)[at], kind=pred.kind, index=rows)


def with_decoys(test: Any, *, seed: int = 0) -> tuple[Any, pd.Index]:
    """The test side with as many decoy rows again, shuffled in among the real ones, and the labels of the real rows.

    A decoy is a row like the real ones: each feature column of the test rows permuted on its own, so the values
    and their distribution are real and only their combination is not. The other row fields (groups, time) are
    those of a permuted real row. A decoy's label is ``decoy-<k>``.
    """
    rng = np.random.default_rng(seed)
    n = len(test.X)
    labels = pd.Index([f"decoy-{k}" for k in range(n)])
    decoy_X = pd.DataFrame(
        {c: test.X[c].iloc[rng.permutation(n)].to_numpy() for c in test.X.columns}, index=labels
    ).astype(test.X.dtypes.to_dict())
    picked, order = rng.permutation(n), rng.permutation(2 * n)
    fields: dict[str, Any] = {}
    for f in dataclasses.fields(test):
        value = getattr(test, f.name)
        if not hasattr(value, "iloc") or len(value) != n:
            continue
        other = decoy_X if f.name == "X" else value.iloc[picked].set_axis(labels)
        fields[f.name] = pd.concat([value.set_axis(value.index.astype(object)), other]).iloc[order]
    return dataclasses.replace(test, **fields), test.X.index


def _joint_gaps(direct: Direct, *, parts: tuple[str, ...], singles: int) -> tuple[dict[str, float], float, str]:
    """The distances of predictions of parts of the test rows from the same rows predicted all at once.

    Args:
        direct: The fitted method.
        parts: Of ``half`` (every second row), ``reversed``, ``tenth`` (every tenth row) and ``decoys`` (the test
            rows with as many decoys shuffled in, :func:`with_decoys`).
        singles: The rows predicted one at a time, spread over the test rows.
    """
    full = direct.predict()
    repeat = distance(full, direct.predict())
    n = len(full.index)
    gaps: dict[str, float] = {}
    batches = {"half": np.arange(0, n, 2), "reversed": np.arange(n)[::-1], "tenth": np.arange(0, n, 10)}
    for name in parts:
        if name == "decoys":
            mixed, real = with_decoys(direct.test)
            gaps[name] = distance(full, _on(direct.predict_on(mixed), real))
            continue
        part = direct.predict(batches[name])
        gaps[name] = distance(_on(full, part.index), part)
    try:
        singles = [direct.predict(np.array([k])) for k in range(0, n, max(n // singles, 1))]
        gaps["single_rows"] = max(distance(_on(full, one.index), one) for one in singles)
    except Exception as error:
        gaps["single_rows"] = float("nan")
        note = f"a single row cannot be predicted: {type(error).__name__}."
    else:
        note = ""
    return gaps, repeat, note


GROUP_FLOOR = 0.01
"""The distance a prediction may move when rows it may not read change, beyond its own noise.

Computing rows in one batch moves a foundation model's predictions by 1e-5 to 1e-3. A model that reads the rows
next to a row, or rows of other groups, moves them by far more on the toys.
"""


def joint_status(detail: dict[str, Any]) -> tuple[Status, float | None, str]:
    """The status, the largest shift and a note of a joint-prediction check, from the numbers it stores.

    A run of the check and a certificate that is read again are judged here, by one rule: the largest of
    ``distances`` may not pass :data:`GROUP_FLOOR` and the noise of a repeated predict call. Without a distance
    nothing was compared, which is ``error``.
    """
    held = [gap for gap in (detail.get("distances") or {}).values() if gap is not None and np.isfinite(gap)]
    if not held:
        return "error", None, "no shift is stored: the check compared nothing"
    worst = float(max(held))
    if moved(worst, float(detail.get("repeat_noise") or 0.0), floor=GROUP_FLOOR):
        return "fail", worst, "a prediction changes with the rows predicted next to it"
    return "pass", worst, ""


def _joint_verdict(direct: Direct, gaps: dict[str, float], repeat: float, note: str, **about: str) -> Verdict:
    """The verdict of a joint-prediction check. A task whose grouping context is ``all_rows`` lets a prediction read
    the rows next to it, so the gate asks nothing there (``respects_groups`` asks which rows it may read).
    """
    detail = {**about, "distances": gaps, "repeat_noise": repeat}
    if direct.test.info.grouping_context == "all_rows":
        return Verdict("skip", detail=detail, note="the grouping context of the task lets a prediction read every row")
    status, worst, why = joint_status(detail)
    return Verdict(status, value=worst, detail=detail, note="; ".join(part for part in (why, note) if part))


def joint_prediction(s: Session) -> Verdict:
    """Gate ``predicts_rows_jointly``: a row's prediction stays in place whatever rows are predicted next to it.

    A foundation model computes a batch at once, which moves its predictions by rounding, up to 1e-3. The gate
    fails above :data:`GROUP_FLOOR`; the largest shift is the value of the result.
    """
    problem = s.first
    direct = s.direct(problem)
    gaps, repeat, note = _joint_gaps(direct, parts=("half", "reversed", "tenth", "decoys"), singles=8)
    return _joint_verdict(direct, gaps, repeat, note, problem=problem)


def joint_prediction_at_size(s: Session) -> Verdict:
    """Gate ``predicts_rows_jointly_at_size``: the comparison of ``predicts_rows_jointly`` on :meth:`Session.at_size`.

    The base toy task is small enough that a wrapper never takes the paths it takes on large data: test rows
    predicted in chunks, a training table cut to a row or cell cap, a capped context. 30,000 train rows and 15,000
    test rows take most of them, so a prediction that depends on which rows share a chunk shows here. A
    foundation model pays for its training rows in every predict call, so the check makes six calls: the full
    test rows twice, every second row, the test rows with as many decoys and two single rows.
    """
    task = s.at_size()
    direct = s.probe.fit(task)
    gaps, repeat, note = _joint_gaps(direct, parts=("half", "decoys"), singles=2)
    return _joint_verdict(direct, gaps, repeat, note, task=task.name)


GROUPS_PROBED = 8


def _contrast(direct: Direct, rows: np.ndarray, context_a: np.ndarray, context_b: np.ndarray) -> tuple[float, float]:
    """How far the predictions of ``rows`` move when the rows next to them change, and the order noise.

    Returns:
        The distance between ``rows`` predicted next to ``context_a`` and next to ``context_b``, and the distance
        between ``rows`` next to ``context_a`` in two orders.
    """
    labels = direct.test.X.index[rows]
    first = direct.predict(np.concatenate([rows, context_a]))
    reordered = direct.predict(np.concatenate([context_a[::-1], rows[::-1]]))
    other = direct.predict(np.concatenate([rows, context_b]))
    return distance(_on(first, labels), _on(other, labels)), distance(_on(first, labels), _on(reordered, labels))


def _relabelled(direct: Direct) -> Direct:
    """The fit with other names for the test groups: the same rows in the same groups.

    The names change in the group key and in the group columns of the roles, which a system reads.
    """
    test = direct.test
    groups = test.groups
    names = {g: f"renamed_{k}" for k, g in enumerate(pd.unique(groups))}
    roles = test.roles
    on = [c for c in test.info.column_roles.group if roles is not None and c in roles.columns]
    if on:
        roles = roles.copy()
        for col in on:
            values = roles[col]
            roles[col] = values.map({v: f"renamed_{col}_{k}" for k, v in enumerate(pd.unique(values))})
    return dataclasses.replace(direct, test=dataclasses.replace(test, groups=groups.map(names), roles=roles))


def _renamed_groups(frame: pd.DataFrame, on: str) -> pd.DataFrame:
    """``frame`` with the names of its groups permuted among themselves: the same rows in the same groups, in the
    same order of first appearance.
    """
    names = pd.unique(frame[on])
    moved = dict(zip(names, np.random.default_rng(toys.SEED).permutation(names), strict=True))
    return frame.assign(**{on: frame[on].map(moved)})


KEY_READ = ("fit_group_names",)
"""The parts of ``respects_groups`` a model that is handed the group key (``GroupKey``) is not failed on."""


def hands_group_key(settings: MethodSettings) -> bool:
    """Whether a method's feature steps hand it the group of each row (the ``GroupKey`` step)."""
    from tabarena.pipeline import GroupKey

    features = settings.pipeline.features
    return any(isinstance(step, GroupKey) for _, step in getattr(features, "steps", ()))


def groups(s: Session) -> Verdict:
    """A prediction reads only the rows the task's grouping context allows, whichever rows come with it.

    On a toy task whose groups carry signal, for each grouping context, with the steps of a run:

    - ``other_groups``: a group's rows next to rows of other groups, and next to rows of yet other groups.
    - ``partial_group``: the same with half of the group's rows, as when a test side holds part of a group.
    - ``own_group`` (``none``): half of a group next to its other half, and next to as many rows of other groups.
    - ``later_rows`` (``past_rows``): the early rows of a group next to its later rows, and next to as many rows
      of other groups.
    - ``group_names``: the test groups renamed, in the group key and in the group columns a system reads.
    - ``fit_group_names`` (``none``): a fit on the same rows with the group names permuted, against a second fit
      on the original names. A model or system that takes a group name as a feature moves. A run whose pipeline
      hands the model the group of each row (the ``GroupKey`` step, which a fit refuses for a class that does not
      read group keys) records it and is not failed on it: the key is a hash of the name, so a model that reads
      it reads which rows belong together and nothing the name says, and another hash is another value.

    The grouped toys cover two rows at each step under ``past_rows`` and a group named by two columns.

    Each must leave the predictions in place beyond their order noise and :data:`GROUP_FLOOR`: rows of other
    groups, and under ``none`` every other row, under ``past_rows`` every later row, are not the model's to read.
    The order noise itself (the same rows in another order, ``row_order``) may not pass :data:`GROUP_FLOOR`.
    """
    problem = s.first
    rng = np.random.default_rng(toys.SEED)
    detail: dict[str, Any] = {"problem": problem}
    failed: list[str] = []
    reads_key = hands_group_key(s.settings)
    for context, columns in toys.GROUP_CASES:
        frame, roles = toys.grouped_case(problem, context, columns=columns)
        case = context if columns == 1 else f"{context}_{columns}_columns"
        task = s.task(f"toy_{problem}_groups_{case}", lambda f=frame: f, problem, **roles)
        direct = s.probe.fit(task)
        group = direct.test.groups.to_numpy()
        step = direct.test.time.to_numpy() if context == "past_rows" else None
        gaps: dict[str, list[tuple[float, float]]] = {}
        for g in rng.permutation(pd.unique(group))[:GROUPS_PROBED]:
            members = np.flatnonzero(group == g)
            if step is not None:
                members = members[np.argsort(step[members], kind="stable")]
            others = rng.permutation(np.flatnonzero(group != g))
            k, half = len(members), len(members) // 2
            gaps.setdefault("other_groups", []).append(_contrast(direct, members, others[:k], others[k : 2 * k]))
            first, second = members[:half], members[half:]
            gaps.setdefault("partial_group", []).append(_contrast(direct, first, others[:half], others[k : k + half]))
            if context == "none":
                gaps.setdefault("own_group", []).append(_contrast(direct, first, second, others[: len(second)]))
            if context == "past_rows":
                gaps.setdefault("later_rows", []).append(_contrast(direct, first, second, others[: len(second)]))
        full = direct.predict()
        renamed = _relabelled(direct).predict()
        gaps["group_names"] = [(distance(full, renamed), distance(full, direct.predict(np.arange(len(group))[::-1])))]
        if context == "none":
            other = s.task(
                f"toy_{problem}_groups_{case}_renamed", lambda f=frame: _renamed_groups(f, toys.GROUP), problem, **roles
            )
            again = distance(full, s.probe.fit(task).predict())
            gaps["fit_group_names"] = [(distance(full, s.probe.fit(other).predict()), again)]
        found = {}
        order = max(p[1] for pairs in gaps.values() for p in pairs)
        if order > GROUP_FLOOR:  # the same rows in another order: a feature or a model that reads the row order
            failed.append(f"{case}/row_order")
        for name, pairs in gaps.items():
            gap, noise = max(p[0] for p in pairs), max(p[1] for p in pairs)
            found[name] = {"distance": gap, "order_noise": noise}
            if moved(gap, noise, floor=GROUP_FLOOR) and not (reads_key and name in KEY_READ):
                failed.append(f"{case}/{name}")
        detail[case] = found
    if reads_key:
        detail["group_key"] = "the pipeline hands the model the group key: fit_group_names is recorded, no gate"
    if failed:
        return Verdict("fail", detail=detail, note=f"predictions read rows the grouping context withholds: {failed}.")
    return Verdict("pass", detail=detail)


def column_names(s: Session) -> Verdict:
    """``uses_column_names``: other column names in another column order change the predictions by more than
    another seed replicate does.
    """
    problem = s.first
    runs = []
    for columns in (False, True):
        change = toys.renamed(s.frame(problem), columns=columns)
        name = f"toy_{problem}_{'renamed' if columns else 'reordered'}"
        task = s.task(name, lambda c=change: c.frame, problem, splits=change.splits)
        runs.append(s.probe.run(task, f"{problem}-{'renamed' if columns else 'reordered'}").ok())
    replicate = s.probe.run(s.base(problem), f"{problem}-replicate", seed_replicate=1).ok()
    between_seeds = distance(s.first_run(problem).arrays.pred_test, replicate.arrays.pred_test)
    gap = distance(runs[0].arrays.pred_test, runs[1].arrays.pred_test)
    changed, held_against = s.beyond_noise(problem, gap)
    detail = {"problem": problem, "distance": gap, **held_against, "distance_between_seed_replicates": between_seeds}
    note = "both runs have the rows in the same other order, so only the columns differ."
    return Verdict("recorded", value=changed and gap > between_seeds, detail=detail, note=note)


def contamination(s: Session) -> Verdict:
    """Gate: the published column order of a test table of the release buys the model nothing.

    The probe of :mod:`tabarena.tools.audit_contamination` on the plain tasks of the session's release
    (:func:`tabarena.certify.contamination.probe_release`). It fits the model class of the registry, so a method
    that is no model of the registry is skipped. A session without a release has nothing to probe, which is an
    error and passes no gate.
    """
    from tabarena.certify.contamination import probe_release
    from tabarena.tools.audit_contamination import resolve_model

    if s.release is None:
        return Verdict("error", note="the tier probes the tasks of a release: name one")
    try:
        resolve_model(s.probe.method)
    except ValueError:
        return Verdict("skip", note="the probe fits a model class of the registry, which this method is not")
    status, detail, note = probe_release(
        s.probe.method, s.release, store=s.release_store, datasets=s.datasets, **s.contamination_options
    )
    return Verdict(status, value=detail["failed"], detail=detail, note=note)


CHECKS: tuple[Check, ...] = (
    Check("ignores_test_labels", "gate", "fast", ignores_test_labels, "test labels do not reach the predictions"),
    Check("validation_report", "gate", "fast", validation_report, "validation predictions are held out"),
    Check("weights", "gate", "fast", weights, "declared weight use is real"),
    Check("metric_in_fit", "gate", "fast", metric_in_fit, "the task metric is called on validation rows only"),
    Check("fitted_state", "gate", "fast", fitted_state, "the fitted state grows only as declared"),
    Check("warmup", "gate", "fast", warmup, "timed phases import nothing new"),
    Check("pinned_files", "gate", "fast", pinned_files, "fetched files are pinned"),
    Check("outbound_calls", "gate", "fast", outbound_calls, "fit and predict call a host only as declared"),
    Check("element_suites", "gate", "fast", element_suites, "named elements pass their suites"),
    Check(
        "fit_without_validation", "gate", "fast", fit_without_validation, "a fit without validation trains as stated"
    ),
    Check("fork_safe", "property", "fast", forked_start, "a forked item predicts like a fresh one"),
    Check("reloads_alike", "gate", "fast", reloads_alike, "a fitted method reloaded in a fresh process predicts alike"),
    Check("seed_sensitive", "property", "fast", seed, "the model seed changes predictions"),
    Check("own_split", "gate", "fast", own_split, "a fit without validation holds out no rows of its own"),
    Check("respects_groups", "gate", "fast", groups, "a prediction reads only the rows its grouping context allows"),
    Check("label_time", "gate", "fast", label_time, "a time that dates the label: test rows come without it"),
    Check("predicts_rows_jointly", "gate", "fast", joint_prediction, "a prediction does not depend on its batch"),
    Check(
        "predicts_rows_jointly_at_size",
        "gate",
        "fast",
        joint_prediction_at_size,
        "the same on a task large enough for the paths a wrapper takes on large data",
    ),
    Check("uses_column_names", "property", "fast", column_names, "column names or order change predictions"),
    Check(
        "contamination",
        "gate",
        "contamination",
        contamination,
        "the published column order of a test table buys nothing",
    ),
)
"""Every check, in the order a certificate lists them."""


def run_check(check: Check, session: Session) -> Result:
    """Run one check; a run it needs that fails, or an exception, gives the status ``error``."""
    started = time.perf_counter()
    try:
        verdict = check.run(session)
    except RunFailedError as error:
        verdict = Verdict("error", note=str(error))
    except Exception as error:
        tail = "".join(traceback.format_exception(type(error), error, error.__traceback__))[-2_000:]
        verdict = Verdict("error", note=f"{type(error).__name__}: {error}", detail={"traceback": tail})
    return Result(
        name=check.name,
        kind=check.kind,
        tier=check.tier,
        status=verdict.status,
        value=verdict.value,
        detail=verdict.detail,
        note=verdict.note,
        seconds=time.perf_counter() - started,
    )
