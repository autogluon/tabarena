"""The contamination tier of certify: does a model know the test rows of a release?

A model pretrained on real tables may have seen the test rows of a benchmark with their labels. The probe is
:mod:`tabarena.tools.audit_contamination`: it fits the model class on one split of a dataset under several column
orders and asks whether the published order predicts the test rows better than the others, which it does for a
memorized table and for no other reason. This module gives the probe the tasks of a release and reads its
verdicts as one gate.

The probe fits the model class of the registry on plain frames, outside the pipeline of a run, so that the columns
reach the model in the order they are handed over. It therefore runs on the tasks whose features are numeric and
categorical only, and on a method that is a model of the registry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from data_foundry.task import Task, TaskSpec

    from tabarena.tools.audit_system import ProbeData

PLAIN_KINDS = frozenset({"numeric", "categorical"})
"""The kinds of feature a probed task may have: a frame of them is fitted without a preprocessing step."""


def plain_tasks(specs: Sequence[TaskSpec], datasets: Sequence[str] | None = None) -> list[TaskSpec]:
    """The tasks of a release the probe runs on: those with numeric and categorical features only.

    Args:
        specs: The task specs of the release.
        datasets: The names to keep; every plain task when ``None``.

    Raises:
        KeyError: A named dataset is not a plain task of the release.
    """
    plain = {
        spec.name: spec
        for spec in sorted(specs, key=lambda spec: spec.name)
        if {kind for _, kind in spec.info.feature_kinds} <= PLAIN_KINDS
    }
    if datasets is None:
        return list(plain.values())
    unknown = sorted(set(datasets) - set(plain))
    if unknown:
        raise KeyError(f"{unknown} are no tasks of the release with numeric and categorical features only.")
    return [plain[name] for name in datasets]


def probe_data(
    task: Task,
    *,
    repeat: int = 0,
    fold: int = 0,
    max_train_rows: int | None = None,
    max_test_rows: int | None = None,
    seed: int = 0,
) -> ProbeData:
    """One split of a task as the probe takes it: the features and labels of its train and its test rows.

    The test labels are read here, by an audit that scores the test rows itself. No run reads them.

    Args:
        task: The task.
        repeat: The repeat of the split.
        fold: The fold of the split.
        max_train_rows: The most train rows, drawn with ``seed``; every row when ``None``.
        max_test_rows: The most test rows, drawn with ``seed``; every row when ``None``.
        seed: The seed of both draws.
    """
    from tabarena.tools.audit_system import ProbeData, _subsample

    split = task.split(repeat, fold)
    train, test = split.train(), split.test()
    labels = task.frame(split.positions("test"))[task.info.target].set_axis(test.X.index)
    X_train, y_train = _subsample(train.X, train.y, max_train_rows, seed)
    X_test, y_test = _subsample(test.X, labels, max_test_rows, seed)
    return ProbeData(
        name=task.name,
        problem_type=task.info.problem_type,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        target_name=task.info.target,
    )


def probe_release(
    method: str,
    release: str,
    *,
    store: str | None = None,
    datasets: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
    **options: Any,
) -> tuple[str, dict[str, Any], str]:
    """Run the probe on the plain tasks of a release and read its verdicts as the result of one gate.

    Args:
        method: A model of the registry.
        release: The release, as ``name@version``.
        store: Where the release is read from; Data Foundry's default when ``None``.
        datasets: The tasks to probe; every plain task of the release when ``None``.
        log: Takes the lines of the probe.
        **options: Passed to :func:`tabarena.tools.audit_contamination.audit_contamination`, such as
            ``n_random_orders``. The rows of a split are capped as the audit caps them unless ``max_train_rows``
            and ``max_test_rows`` say otherwise, and a fit gets one GPU when the machine has one unless
            ``num_gpus`` says otherwise.

    Returns:
        The status, the numbers behind it (the verdict of every dataset, the failed and the warned ones, the
        tasks of the release that were left out, and whether ``datasets`` chose among the plain ones), and one
        sentence for a reader. The status is ``fail`` when the probe fails a dataset and ``error`` when it
        reached no verdict on any. Else it is ``pass`` for a probe of every plain task and ``recorded`` for one
        of the tasks ``datasets`` names: a part of the release passes no gate.
    """
    from data_foundry.release import get_release
    from data_foundry.task import Task

    from tabarena.run import Machine
    from tabarena.tools import audit_contamination as audit

    specs = list(get_release(release, store=store).tasks())
    probed = plain_tasks(specs, datasets)
    caps = {"max_train_rows": audit.DEFAULT_MAX_TRAIN_ROWS, "max_test_rows": audit.DEFAULT_MAX_TEST_ROWS}
    rows = {name: options.pop(name, default) for name, default in caps.items()}
    seed = options.get("seed", 0)
    options.setdefault("num_gpus", min(1, Machine.detect().gpus))
    data = [probe_data(Task.load(spec.name, release=release, store=store), seed=seed, **rows) for spec in probed]
    results = audit.audit_contamination(method, datasets=data, log=log, **options)
    verdicts = {r.dataset: r.verdict for r in results if r.check == audit.VERDICT_CHECK}
    failed, warned = audit.leakage_tuple(results, audit.FAIL), audit.leakage_tuple(results, audit.WARN)
    detail = {
        "release": release,
        "verdicts": verdicts,
        "failed": list(failed),
        "warned": list(warned),
        "reasons": {r.dataset: r.summary for r in results if r.check == audit.VERDICT_CHECK},
        "left_out": sorted({spec.name for spec in specs} - {spec.name for spec in probed}),
        "chosen": None if datasets is None else sorted(datasets),
    }
    decided = [name for name, verdict in verdicts.items() if verdict != audit.SKIP]
    if failed:
        return "fail", detail, f"the published column order predicts the test rows of {list(failed)} better"
    if not decided:
        few = f"it calibrates on {audit.CALIBRATION_MIN_DATASETS} tasks or more"
        return "error", detail, f"the probe reached no verdict on the {len(probed)} tasks it ran on; {few}"
    note = f"no memory of a test table on {len(decided)} tasks" + (f"; look at {list(warned)}" if warned else "")
    if datasets is not None and len(probed) < len(plain_tasks(specs)):
        return "recorded", detail, note + "; the other plain tasks of the release were not probed"
    return "pass", detail, note
