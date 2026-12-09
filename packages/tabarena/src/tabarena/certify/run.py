"""Run the checks of a tier on one method and write its certificate."""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tabarena.certify.certificate import TIERS, Certificate, CheckResult, new_certificate, write_certificate
from tabarena.certify.checks import CHECKS, Session, fetched_files, run_check
from tabarena.certify.probe import Probe, RunFailedError
from tabarena.run import Budget, Machine, lock_hash

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from data_foundry.task import Task

    from tabarena.certify.checks import Result


def _observed(session: Session) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    """The modules and distributions of a fit in a fresh process, and what else it showed."""
    problem = session.first
    run = session.probe.run_child(session.base(problem), f"{problem}-fresh", observe=True)
    child = run.child or {}
    files, _, _ = fetched_files(child)
    machine = Machine.detect()
    observed = {
        "fetched_files": files,
        "api_versions": list(run.record.versions.api_versions),
        "lock_hash": lock_hash(),
        "machine": {"cpus": machine.cpus, "gpus": machine.gpus, "memory_gb": round(machine.memory_gb, 1)},
    }
    return child.get("modules", {}), child.get("packages", {}), observed


def certify(
    method: str,
    *,
    tier: str = "fast",
    config: int = 0,
    only: Sequence[str] | None = None,
    work: str | Path | None = None,
    out: str | Path | None = None,
    inner_folds: int | None = 3,
    budget: Budget | None = None,
    fit_budget_s: float | None = None,
    large_task: Task | None = None,
    short_budget_s: float = 30.0,
    limit_configs: Sequence[int] = (),
    release: str | None = None,
    release_store: str | None = None,
    datasets: Sequence[str] | None = None,
    contamination_options: dict[str, Any] | None = None,
    progress: Callable[[Result], None] | None = None,
    write: bool = True,
) -> Certificate:
    """Run the checks of a tier on a method and return its certificate.

    Args:
        method: The registered method.
        tier: ``fast`` (toy tasks, minutes), ``large`` (the row budget and the declared limits) or
            ``contamination`` (the model on the test tables of a release under several column orders).
        config: The config the checks run.
        only: Names of the checks to run; every check of the tier when ``None``.
        work: A folder for tasks, results and logs; a temporary one when ``None``.
        out: The folder certificates are kept in (:func:`~tabarena.certify.certificates_folder`).
        inner_folds: The inner folds of a run for a method whose splitter has more; ``None`` keeps its own.
        budget: The budget of a run; that of :class:`~tabarena.certify.probe.Probe` when ``None``, which is
            short for a system.
        fit_budget_s: The fit budget of a run, in place of the one in ``budget``. A system that needs longer
            than the default to give any prediction gets more here.
        large_task: The task of the large tier; a toy with 20,000 rows when ``None``.
        short_budget_s: The fit budget of the time-limit check.
        limit_configs: Further configs the time-limit check runs, such as the extremes of the search space.
        release: The release the contamination tier probes, as ``name@version``.
        release_store: Where that release is read from; Data Foundry's default when ``None``.
        datasets: The tasks of the release the contamination tier probes; every plain one when ``None``.
        contamination_options: Options of the contamination probe
            (:func:`tabarena.certify.contamination.probe_release`).
        progress: Called with the result of each check as it ends.
        write: Whether the certificate is written to ``out``.

    Raises:
        ValueError: An unknown tier or check name, or the contamination tier without a release.
    """
    names = {check.name for check in CHECKS}
    if tier not in TIERS:
        raise ValueError(f"the tiers are {', '.join(TIERS)}, not {tier!r}.")
    if tier == "contamination" and release is None:
        raise ValueError("the contamination tier probes the tasks of a release: name one with release=.")
    if only is not None and set(only) - names:
        raise ValueError(f"{sorted(set(only) - names)} are no checks; there are {sorted(names)}.")
    folder = Path(tempfile.mkdtemp(prefix="tabarena-certify-")) if work is None else Path(work)
    probe = Probe(method, folder, config=config, inner_folds=inner_folds, budget=budget)
    if fit_budget_s is not None:
        probe = dataclasses.replace(probe, budget=dataclasses.replace(probe.budget, fit_s=fit_budget_s))
    session = Session(
        probe,
        large_task=large_task,
        short_budget_s=short_budget_s,
        limit_configs=tuple(limit_configs),
        release=release,
        release_store=release_store,
        datasets=None if datasets is None else tuple(datasets),
        contamination_options=contamination_options,
    )
    results = []
    for check in CHECKS:
        if check.tier != tier or (only is not None and check.name not in only):
            continue
        result = run_check(check, session)
        results.append(result)
        if progress is not None:
            progress(result)
    try:
        modules, packages, observed = _observed(session)
    except RunFailedError as error:
        modules, packages, observed = {}, {}, {"error": str(error)}
    certificate = new_certificate(
        method,
        (config,),
        modules=modules,
        packages=packages,
        results=[CheckResult(**dataclasses.asdict(result)) for result in results],
        observed=observed,
        probe={
            "inner_folds": inner_folds,
            "study": probe.study(),
            "budget": dataclasses.asdict(probe.budget),
            "large_task": None if tier != "large" else session.large().name,
            "short_budget_s": short_budget_s,
            "limit_configs": list(limit_configs),
            "release": release if tier == "contamination" else None,
        },
    )
    if write:
        path = write_certificate(certificate, out)
        certificate = Certificate.model_validate_json(path.read_text())
    return certificate
