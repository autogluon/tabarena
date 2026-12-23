"""What a ledger says next to what is frozen and what is stored: the roster page and the status of every entrant.

The roster page is written from the ledger and the histories of its methods alone, so it is the same on every
machine. The status reads a result store.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

    from tabarena.contexts.tabarena_v0pt2.ledger.model import Decision, Entrant, Ledger
    from tabarena.contexts.tabarena_v0pt2.run_config import RunConfig
    from tabarena.method.history import Version
    from tabarena.store import ResultStore

ROSTER_PAGE = Path(__file__).parent.parent / "arena" / "ROSTER.md"
"""The summary of the ledger and of its methods' histories, next to the config."""
LIMITS = {"max_rows": "rows", "max_features": "features", "max_cells": "cells", "max_classes": "classes"}
ENTRANT_COLUMNS = (
    "entrant",
    "line",
    "state",
    "version",
    "current_version",
    "stored",
    "scope",
    "splits",
    "results",
    "planned",
    "missing",
    "open",
    "excluded",
    "record_versions",
    "note",
)
"""The columns of :func:`entrant_status`."""
RUN_COLUMNS = (
    "run",
    "kind",
    "splits",
    "configs",
    "entrant",
    "results",
    "planned",
    "missing",
    "open",
    "excluded",
    "answer",
)
"""The columns of :func:`run_status`."""


def frozen_version(entrant: Entrant) -> Version | None:
    """The version of its method's history an entrant runs; ``None`` when the history has no such version."""
    from tabarena.method.history import read_history

    return next((found for found in read_history(entrant.method) if found.version == entrant.version), None)


def history_faults(ledger: Ledger) -> list[str]:
    """Where a ledger and the histories of its methods do not agree, one sentence each.

    An entrant runs a version its method's history has. And the history of a method ends with a version an entrant
    of the method runs: a version that was frozen after the last entrant is a new entrant, which someone adds.
    """
    from tabarena.method.history import current_version

    faults, newest = [], {}
    for entrant in ledger.entrants:
        if frozen_version(entrant) is None:
            faults.append(f"{entrant.id} runs version {entrant.version}, which the history of its method lacks.")
        newest.setdefault(entrant.method, set()).add(entrant.version)
    for method, held in newest.items():
        current = current_version(method)
        if current and current not in held:
            faults.append(
                f"{method} is at version {current}, which no entrant runs: add an entrant for it to the ledger."
            )
    return faults


def _validation_name(chosen: Any) -> str:
    folds, fraction = getattr(chosen, "folds", None), getattr(chosen, "fraction", None)
    if folds is not None:
        return f"{folds} folds"
    return type(chosen).__name__ if fraction is None else f"{type(chosen).__name__} {fraction:g}"


def _validation(entrant: Entrant, config: type[RunConfig]) -> str:
    chosen = config.resolve(entrant.as_method())
    if chosen.validation is not None:
        return _validation_name(chosen.validation)
    if chosen.decision_validation is None:
        return "none, one fit"
    return f"none, one fit; {_validation_name(chosen.decision_validation)} on threshold tasks"


def _post_hoc(entrant: Entrant, config: type[RunConfig]) -> str:
    """The calibration and the decision rule of an entrant's results: those fitted in its run, then those applied
    when its results are read.
    """
    fitted = [f"{type(element).__name__} in the run" for element in entrant.pipeline.values() if element is not None]
    read = [f"{type(element).__name__} on read" for element in config.post_hoc_of(entrant.method, entrant.id).values()]
    return ", ".join(fitted + read) or "none"


def _limits(settings: dict[str, Any]) -> str:
    parts = [f"{label} ≤ {settings[name]:,}" for name, label in LIMITS.items() if settings.get(name) is not None]
    kinds = settings.get("problem_types")
    without = sorted({"binary", "multiclass", "regression"} - set(kinds)) if kinds else []
    parts += [f"no {kind}" for kind in without]
    return "; ".join(parts) or "none"


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return [*lines, *("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows), ""]


def _named(entrants: tuple[str, ...], core_roster: tuple[str, ...]) -> str:
    if len(entrants) > 4 and entrants == core_roster:
        return f"the {len(entrants)} of the core roster"
    return ", ".join(entrants)


def _entrant_row(ledger: Ledger, config: type[RunConfig], entrant: Entrant, configs: int) -> list[Any]:
    from tabarena.contexts.tabarena_v0pt2.runs import RunSettings

    version = frozen_version(entrant)
    frozen = version.frozen if version else {}
    settings = frozen.get("settings", {})
    return [
        ledger.line(entrant.id),
        entrant.id,
        f"{entrant.version} ({version.frozen_on})" if version else f"{entrant.version} (not frozen)",
        frozen.get("kind", ""),
        RunSettings.track(entrant.method).upper(),
        _validation(entrant, config),
        _post_hoc(entrant, config),
        f"{configs} of {frozen.get('configs', {}).get('count', '?')}",
        len(settings.get("fallbacks", [])),
        _limits(settings),
    ]


def _action(action: str, decision: Decision) -> str:
    if action == "configs":
        return f"configs = {decision.configs}"
    if action == "post-hoc":
        stated = ", ".join(
            f"{place} = {'none' if element is None else type(element).__name__}"
            for place, element in decision.post_hoc.items()
        )
        return f"post-hoc {stated}"
    return action


def roster_page(config: type[RunConfig]) -> str:
    """The summary of a config's ledger as Markdown: its leaderboard, entrants, runs, decisions and versions."""
    from tabarena.contexts.tabarena_v0pt2.ledger.read import changes
    from tabarena.method.history import read_history

    ledger = config.ledger
    standing = ledger.standing()
    columns = [
        "Line",
        "Entrant",
        "Version",
        "Kind",
        "Machine",
        "Validation",
        "Post-hoc",
        "Configs",
        "Fallback steps",
        "Limits",
    ]
    lines = [
        "# The roster of TabArena-v0.2",
        "",
        "Written by `python -P -m tabarena.contexts.tabarena_v0pt2.ledger write` from the ledger",
        "(`ledger.py` next to this file) and the histories of its methods (`frozen.json` in each model folder).",
        "Change those and write this file again; a test fails while it differs.",
        "",
        f"The leaderboard is the chosen entrant of every line on the `{config.splits}` splits of `{config.release}`.",
        "An entrant is a method at one version of its history, named by the method and the day it was defined.",
        "",
        "## On the leaderboard",
        "",
        "Version is the method's version and the day it was frozen. A model without validation gets the one after",
        "the semicolon on threshold tasks (binary, metric on labels), so that a decision rule has rows to be fitted on.",
        "Post-hoc is the calibration and the decision rule of its results: fitted in the run, or fitted on the",
        "stored validation predictions when the results are read, each kept where it lowers the validation error.",
        "Configs are those on the leaderboard, of those the version froze. Fallback steps are the steps an item",
        "takes after it ran out of memory or time.",
        "",
    ]
    rows = [
        _entrant_row(ledger, config, ledger.entrant(found), standing.configs.get(found, 1))
        for found in standing.chosen.values()
    ]
    lines += _table(columns, rows)

    if standing.second:
        lines += [
            "A second row is the cheaper version of a line, shown next to it and outside the rating:",
            ", ".join(f"{entrant} next to {standing.chosen[line]}" for line, entrant in standing.second.items()) + ".",
            "",
        ]

    others = [entrant for entrant in ledger.entrants if standing.state(entrant.id) != "chosen"]
    lines += ["## Other entrants", ""]
    if others:
        rows = [
            [
                *_entrant_row(ledger, config, entrant, standing.configs.get(entrant.id, 1))[:3],
                standing.state(entrant.id),
                entrant.parent or "",
                ", ".join(ledger.scope_of(entrant.id) or ("every dataset",)),
                changes(ledger, entrant, config),
                ", ".join(f"{step}: {pick}" for step, pick in entrant.picks.items()),
                entrant.note,
            ]
            for entrant in others
        ]
        lines += [
            "Changes are what the entrant's entry states against its parent's. The scope is the dataset subsets the",
            "replaced elements act on: an entrant has results of its own there, and its parent's on the others.",
            "",
        ]
        lines += _table(["Line", "Entrant", "Version", "State", "Parent", "Scope", "Changes", "Picks", "Note"], rows)
    else:
        lines += ["None: every entrant of the ledger is on the leaderboard.", ""]

    lines += [
        "## Core roster",
        "",
        "The entrants the core split counts are computed from, each at its default config on every split of a",
        "dataset. A new model does not join it.",
        "",
        ", ".join(standing.core_roster) + ".",
        "",
        "## Runs",
        "",
    ]
    lines += [
        "A run asks a question of its entrants. Its answer is what the maintainers read from its results and what",
        "follows from it; a run without one is open.",
        "",
    ]
    rows = [
        [
            run.name,
            run.kind,
            run.splits if run.subset is None else f"{run.splits}, on {run.subset}",
            run.configs,
            _named(run.entrants, standing.core_roster),
            ledger.study_of(run.entrants[0]) or "the methods' own keys",
            run.question,
            "open" if run.answer is None else f"{run.answer.text} ({run.answer.date}, {run.answer.decided_by})",
            "; ".join(f"{decision.date} {', '.join(decision.actions)}" for decision in ledger.decisions_of(run.name)),
        ]
        for run in ledger.runs
    ]
    header = ["Run", "Kind", "Splits", "Configs", "Entrants", "Results under", "Question", "Answer", "Decisions"]
    lines += _table(header, rows)

    used = {key for entrant in ledger.entrants for key in ledger.scope_of(entrant.id) or ()}
    used |= {run.subset for run in ledger.runs if run.subset is not None}
    lines += [
        "## Subsets in use",
        "",
        "The dataset subsets an entrant differs from its parent on, or a run is on (`dataset_subsets.py`).",
        "",
    ]
    lines += _table(
        ["Subset", "Datasets"],
        [[subset.key, subset.about or subset.label] for subset in ledger.subsets if subset.key in used],
    )

    lines += ["## Open questions", "", "What the protocol leaves open, and what takes it up again.", ""]
    lines += _table(
        ["Question", "State", "What holds now", "Taken up again by", "Run"],
        [[q.asks, q.state, q.holds, q.reopen, q.run or ""] for q in ledger.questions],
    )

    lines += ["## Decisions", ""]
    rows = [
        [
            decision.date,
            ", ".join(_action(action, decision) for action in decision.actions),
            _named(decision.entrants, standing.core_roster),
            ledger.evidence_of(decision),
            decision.run or "",
            decision.decided_by,
        ]
        for decision in ledger.decisions
    ]
    lines += _table(["Day", "Decision", "Entrants", "Evidence", "Run", "By"], rows)

    lines += ["## Versions", "", "Every version of a method of the ledger, with the entrant that runs it.", ""]
    rows = []
    for method in dict.fromkeys(entrant.method for entrant in ledger.entrants):
        runs_it = {entrant.version: entrant.id for entrant in ledger.entrants if entrant.method == method}
        rows += [
            [method, found.version, found.frozen_on, runs_it.get(found.version, ""), found.note]
            for found in read_history(method)
        ]
    lines += _table(["Method", "Version", "Frozen on", "Entrant", "What changed"], rows)
    return "\n".join(lines)


def _held(context, store: ResultStore, method: str, splits) -> dict[str, Any]:
    """The state of a method against its plan on a split set, as the columns the two status tables share."""
    try:
        store.live(method)
    except FileNotFoundError:  # no upload of the method
        return {"results": "none", "planned": len(context.planned(method, splits)), "missing": None, "open": None}
    state = context.state(store, method, splits=splits)
    return {
        "results": state.state,
        "planned": state.planned,
        "missing": state.missing,
        "open": state.open,
        "excluded": len(state.excluded),
    }


def entrant_status(config: type[RunConfig], store: ResultStore) -> pd.DataFrame:
    """Every entrant of a config's ledger against the leaderboard's splits, from a result store.

    An entrant is ready for a decision when its ``results`` are ``complete``: every planned item has a record
    and none is excluded, so the entrant has no imputed cell. An entrant with a scope is held against the plan
    with its own results inside the scope and its parent's outside it. ``record_versions`` counts the records of
    its own results by the version of the method they state: a version that only changed the fallback steps ran
    the failed items alone, and the records of an earlier version count as the entrant's.

    Returns:
        :data:`ENTRANT_COLUMNS`, one row per entrant in the order of the ledger. ``current_version`` is the
        version the method's history ends with, ``stored`` the study the entrant's own results are under (empty
        for the method's own keys, ``no run`` while no run holds it), ``results`` is ``none`` without an upload,
        and ``note`` says when the entrant was built on an entrant its line no longer shows.
    """
    import pandas as pd

    from tabarena.contexts.tabarena_v0pt2.ledger.read import Reader
    from tabarena.method.history import current_version

    ledger, reader = config.ledger, Reader(config, store)
    rows = []
    for entrant in ledger.entrants:
        state, study = reader.state(entrant.id), ledger.study_of(entrant.id)
        counts = reader.record_versions(entrant.id)
        rows.append(
            {
                "entrant": entrant.id,
                "line": ledger.line(entrant.id),
                "state": reader.standing.state(entrant.id),
                "version": entrant.version,
                "current_version": current_version(entrant.method),
                "stored": "no run" if study is None else study,
                "scope": ", ".join(ledger.scope_of(entrant.id) or ()),
                "splits": config.splits,
                "results": state.state if reader.uploaded(entrant.id) else "none",
                "planned": state.planned,
                "missing": state.missing if reader.uploaded(entrant.id) else None,
                "open": state.open if reader.uploaded(entrant.id) else None,
                "excluded": len(state.excluded),
                "record_versions": ", ".join(f"{version or 'none'}: {count:,}" for version, count in counts.items()),
                "note": reader.built_on(entrant.id),
            }
        )
    return pd.DataFrame(rows, columns=list(ENTRANT_COLUMNS))


def version_notes(config: type[RunConfig], store: ResultStore) -> list[str]:
    """Every entrant whose own records state another version of its method than the entrant's, one sentence each
    (:meth:`~tabarena.contexts.tabarena_v0pt2.ledger.read.Reader.version_notes`). The records count; the
    sentences are there to be read.
    """
    from tabarena.contexts.tabarena_v0pt2.ledger.read import Reader

    reader = Reader(config, store)
    return [note for entrant in config.ledger.entrants for note in reader.version_notes(entrant.id)]


def entrant_pipeline(entrant: Entrant) -> dict[str, Any]:
    """The pipeline elements an entrant's certificate is made with, as an item stores them: those it replaces, without
    the ones :func:`~tabarena.certify.certificate.read_elements` leaves out.
    """
    from tabarena.certify.certificate import read_elements
    from tabarena.run.plan import stored_study

    return read_elements(stored_study(entrant.pipeline) or {})


def certificate_notes(ledger: Ledger, folder: str | Path | None = None) -> list[str]:
    """Every entrant whose pipeline replaces feature steps and that has no certificate made with its pipeline in
    which ``respects_groups`` passes and that holds for the installed code, one sentence each.

    Feature steps decide what a model reads of a row and of its group (``GroupKey`` hands it the group), so the
    method's own certificate does not cover them. ``ledger certify <entrant>`` makes the certificate.
    """
    from tabarena.certify.certificate import why_not_covered

    notes = []
    for entrant in ledger.entrants:
        if "features" not in entrant.pipeline:
            continue
        why = why_not_covered(entrant.method, entrant_pipeline(entrant), folder)
        if why:
            notes.append(f"{entrant.id}: {why}: ledger certify {entrant.id} --only respects_groups.")
    return notes


def run_status(config: type[RunConfig], store: ResultStore, runs: list[str] | None = None) -> pd.DataFrame:
    """Every run of a config's ledger against its own plan, from a result store.

    Args:
        config: The config with the ledger.
        store: The result store of the arena.
        runs: The runs to read; every run when ``None``.

    Returns:
        :data:`RUN_COLUMNS`, one row per entrant of a run. A run of entrants with a scope is held against the
        datasets of the scope, and one whose results are stored under its name is read from there. ``answer``
        is the run's answer, ``to answer`` for a run without one whose entrants are all complete, and ``open``
        for one still running.
    """
    import pandas as pd

    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2.ledger.read import within

    ledger = config.ledger
    rows = []
    for run in ledger.runs:
        if runs is not None and run.name not in runs:
            continue
        settings = config.settings(run=run.name)
        side = store.of_study(settings.study)
        context = TabArenaV0pt2Context(config.release, n_configs=settings.configs())
        splits = context.split_set(run.splits)
        if settings.datasets is not None or settings.on is not None:
            splits = within(splits, settings.dataset_names(context))
        held = {found: _held(context, side, ledger.entrant(found).method, splits) for found in run.entrants}
        if run.answer is not None:
            answer = run.answer.text
        elif all(state["results"] == "complete" for state in held.values()):
            answer = "to answer"
        else:
            answer = "open"
        for found in run.entrants:
            rows.append(
                {"run": run.name, "kind": run.kind, "splits": run.splits, "configs": run.configs, "entrant": found}
                | held[found]
                | {"answer": answer}
            )
    return pd.DataFrame(rows, columns=list(RUN_COLUMNS))


def plan_command(config: type[RunConfig], run: str, store: str = "<run store>", results: str = "<result store>") -> str:
    """The ``tabflow plan`` command that writes the work items of a run of the ledger into a run store.

    ``results`` is the store of the methods' earlier results, from which each dataset starts at the fallback step
    its earlier run needed.

    A run with a scope names the datasets of its splits the scope holds, which reads the release.

    Raises:
        ValueError: The run departs from the protocol of the arena, which one ``tabflow plan`` does not state:
            plan it from ``config.settings(run=...)``.
    """
    settings = config.settings(run=run)
    if settings.study:
        raise ValueError(
            f"The run {run} departs from the protocol of the arena, so it is planned as the study {settings.study}: "
            f"plan it with {config.__name__}.settings(run={run!r}).plan()."
        )
    counts = set(settings.configs().values())
    parts = [f"tabflow plan --store {store} --release {settings.release} --arena tabarena-v0.2 --results {results}"]
    parts.append(f"--splits {settings.splits} --configs {counts.pop()}")
    parts += [f"--method {method}" for method in settings.roster]
    if settings.on is None:
        datasets = settings.datasets or ()
    else:  # a run with a scope names the datasets the scope holds
        from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context

        datasets = settings.dataset_names(TabArenaV0pt2Context(settings.release))
    parts += [f"--dataset {dataset}" for dataset in datasets]
    parts += [f"--start-step {m}:{d}:{step}" for m, by in settings.start_steps.items() for d, step in by.items()]
    if settings.start_steps:
        parts.append(f"--start-reason {shlex.quote(settings.start_reason)}")
    return " ".join(parts)
