"""What a ledger is made of: entrants, runs, decisions, and how they fold into a leaderboard.

:mod:`tabarena.contexts.tabarena_v0pt2.ledger.entries` holds the ledger of TabArena-v0.2 itself. This module has
no entry of it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Literal

from tabarena.contexts.tabarena_v0pt2.run_config import VALIDATION, Method

ENTRANT_ID = re.compile(r"(?P<method>[^@\s]+)@(?P<date>\d{4}-\d{2}-\d{2})(?P<letter>[a-z]?)")
"""An entrant id: the method, the day the entrant was defined, and a letter for a second one of that day."""
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
"""What can name a run: the name is in the keys of its results and in its launches."""
RunKind = Literal["datasets", "model", "study"]
RUN_KINDS: tuple[str, ...] = ("datasets", "model", "study")
Action = Literal["admit", "choose", "retire", "configs", "core-roster"]
ACTIONS: tuple[str, ...] = ("admit", "choose", "retire", "configs", "core-roster")
State = Literal["candidate", "admitted", "chosen", "retired"]


class LedgerError(ValueError):
    """The entries of a ledger do not fit together."""


@dataclass(frozen=True)
class Entrant:
    """A method as it enters the arena: a registry method at one version of its history, with its validation.

    Args:
        id: ``<method>@<YYYY-MM-DD>``, the name a run calls the method by and the day the entrant was defined
            (a letter after the day for a second entrant of the method on it). What the entrant changes is not in
            its name: it is the difference to its parent, and ``note`` says it in a sentence.
        version: The version of the method's history (``tabarena.method.history``) the entrant runs.
        validation: The inner validation of every fit: :data:`~tabarena.contexts.tabarena_v0pt2.run_config.VALIDATION`
            for the config's own, an element, ``None`` for one fit on all sampled rows, or
            :data:`~tabarena.contexts.tabarena_v0pt2.run_config.AS_METHOD` for the method's own, as a system has.
        parent: The entrant this one was made from. The entrants that share a root are a line, and a leaderboard
            has one row per line.
        note: What the entrant changes against its parent.
    """

    id: str
    version: str
    validation: Any = VALIDATION
    parent: str | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if ENTRANT_ID.fullmatch(self.id) is None:
            raise LedgerError(
                f"An entrant is named <method>@<YYYY-MM-DD>, with a letter for a second one; not {self.id!r}."
            )
        date.fromisoformat(self.date)

    @property
    def method(self) -> str:
        """The name a run calls the method by."""
        return ENTRANT_ID.fullmatch(self.id)["method"]

    @property
    def date(self) -> str:
        """The day the entrant was defined."""
        return ENTRANT_ID.fullmatch(self.id)["date"]

    def as_method(self, configs: int = 1) -> Method:
        """The entrant as a method of a run's roster, with ``configs`` configs."""
        return Method(configs=configs, validation=self.validation)


@dataclass(frozen=True)
class Run:
    """Work under the protocol of the arena: what ran, on what, and the question it answers.

    Args:
        name: The name of the run, for its launches.
        kind: ``datasets`` runs the core roster on every split of datasets, which gives them their core split
            counts. ``model`` runs entrants of one model. ``study`` runs entrants of several models that share a
            question.
        question: What the run answers, in one sentence.
        entrants: The entrants, at most one per method.
        subset: A subset of the arena. ``full`` is for a ``datasets`` run; every other run is on ``core``, or on
            ``lite`` as a pilot.
        configs: The configs of every entrant, counted from its default.
        datasets: The datasets of the subset the run is on; all of them when ``None``.
    """

    name: str
    kind: RunKind
    question: str
    entrants: tuple[str, ...]
    subset: str = "core"
    configs: int = 1
    datasets: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if RUN_NAME.fullmatch(self.name) is None:
            raise LedgerError(f"A run is named with letters, digits, '.', '_' and '-'; not {self.name!r}.")
        if self.kind not in RUN_KINDS:
            raise LedgerError(f"The run {self.name} is of no kind {self.kind!r}; a run is one of {RUN_KINDS}.")
        if self.configs < 1 or not self.entrants or not self.question.strip():
            raise LedgerError(f"The run {self.name} needs a question, an entrant and at least the default config.")
        if self.kind == "datasets" and (self.subset, self.configs) != ("full", 1):
            raise LedgerError(
                f"The run {self.name} gives datasets their core counts: the default config on the full subset."
            )


@dataclass(frozen=True)
class Decision:
    """A call a maintainer made on the leaderboard, with what it was made on.

    Args:
        date: The day of the decision.
        action: ``admit`` puts entrants into the view of their line. ``choose`` makes each the row of its line on
            the leaderboard, in place of the entrant that was. ``retire`` takes entrants off both. ``configs`` sets
            the configs an admitted entrant has on the leaderboard. ``core-roster`` names the entrants the core
            split counts are computed from.
        entrants: The entrants the decision is on.
        evidence: What the decision was made on: the comparison and its numbers.
        run: The run of the ledger that produced the evidence, when one did.
        configs: The config count of a ``configs`` decision.
        decided_by: Who decided. A person, never a rule or a program.
    """

    date: str
    action: Action
    entrants: tuple[str, ...]
    evidence: str
    run: str | None = None
    configs: int | None = None
    decided_by: str = "maintainers"

    def __post_init__(self) -> None:
        date.fromisoformat(self.date)
        if self.action not in ACTIONS:
            raise LedgerError(f"A decision is one of {ACTIONS}; not {self.action!r}.")
        if not self.entrants or not self.evidence.strip() or not self.decided_by.strip():
            raise LedgerError(f"The decision of {self.date} ({self.action}) names entrants, evidence and who decided.")
        if (self.action == "configs") != (self.configs is not None) or (self.configs is not None and self.configs < 1):
            raise LedgerError(f"A configs decision states the config count, and no other decision does ({self.date}).")


@dataclass(frozen=True)
class Standing:
    """Where the entrants of a ledger stand after its decisions.

    Attributes:
        chosen: The entrant on the leaderboard of every line that has one, by line.
        admitted: The entrants in the view of their line, the chosen ones included, in the order they came in.
        retired: The entrants a decision took off.
        configs: The configs an admitted entrant has on the leaderboard, where a decision set them.
        core_roster: The entrants the core split counts are computed from.
    """

    chosen: dict[str, str] = field(default_factory=dict)
    admitted: tuple[str, ...] = ()
    retired: tuple[str, ...] = ()
    configs: dict[str, int] = field(default_factory=dict)
    core_roster: tuple[str, ...] = ()

    def state(self, entrant: str) -> State:
        """``chosen``, ``admitted``, ``retired``, or ``candidate`` for an entrant no decision is on."""
        if entrant in self.chosen.values():
            return "chosen"
        if entrant in self.admitted:
            return "admitted"
        return "retired" if entrant in self.retired else "candidate"


@dataclass(frozen=True)
class Ledger:
    """The entrants of an arena, the runs under its protocol, and the decisions on its leaderboard.

    Only what someone decided is written into a ledger. What was measured (which splits an entrant has results
    on, its errors, its Elo) is read from the result store.

    Raises:
        LedgerError: The entries do not fit together: an id is used twice, a parent, an entrant of a run or of a
            decision is unknown, the parents run in a circle, a run holds two entrants of one method, the
            decisions are out of order, or a decision is on an entrant in a state it does not apply to.
    """

    entrants: tuple[Entrant, ...]
    runs: tuple[Run, ...] = ()
    decisions: tuple[Decision, ...] = ()

    def __post_init__(self) -> None:
        ids = [entrant.id for entrant in self.entrants]
        twice = sorted({found for found in ids if ids.count(found) > 1})
        if twice:
            raise LedgerError(f"Entrant ids are used once; twice: {twice}.")
        known = set(ids)
        for entrant in self.entrants:
            if entrant.parent is not None and entrant.parent not in known:
                raise LedgerError(f"The parent of {entrant.id} is no entrant of the ledger: {entrant.parent!r}.")
            self.line(entrant.id)  # raises on a circle
        names = [run.name for run in self.runs]
        twice = sorted({found for found in names if names.count(found) > 1})
        if twice:
            raise LedgerError(f"Run names are used once; twice: {twice}.")
        for run in self.runs:
            self._known(run.entrants, f"the run {run.name}")
            methods = [self.entrant(found).method for found in run.entrants]
            if len(set(methods)) < len(methods):
                raise LedgerError(f"The run {run.name} holds two entrants of one method; a run has one per method.")
        for earlier, later in zip(self.decisions, self.decisions[1:], strict=False):
            if later.date < earlier.date:
                raise LedgerError(
                    f"Decisions are listed in the order they were made; {later.date} is after {earlier.date}."
                )
        for decision in self.decisions:
            self._known(decision.entrants, f"the decision of {decision.date}")
            if decision.run is not None and decision.run not in names:
                raise LedgerError(f"The decision of {decision.date} names no run of the ledger: {decision.run!r}.")
        self.standing()  # raises on a decision that does not apply

    def _known(self, entrants: tuple[str, ...], where: str) -> None:
        known = {entrant.id for entrant in self.entrants}
        unknown = sorted(set(entrants) - known)
        if unknown:
            raise LedgerError(f"No entrants of the ledger, in {where}: {unknown}.")

    def entrant(self, found: str) -> Entrant:
        """The entrant with the id ``found``.

        Raises:
            KeyError: The ledger has no such entrant.
        """
        for entrant in self.entrants:
            if entrant.id == found:
                return entrant
        raise KeyError(f"The ledger has no entrant {found!r}.")

    def run(self, name: str) -> Run:
        """The run named ``name``.

        Raises:
            KeyError: The ledger has no such run.
        """
        for run in self.runs:
            if run.name == name:
                return run
        raise KeyError(f"The ledger has no run {name!r}; it has {[run.name for run in self.runs]}.")

    def line(self, entrant: str) -> str:
        """The line of an entrant: the method of the entrant its parents end at."""
        walked = [entrant]
        while (parent := self.entrant(walked[-1]).parent) is not None:
            if parent in walked:
                raise LedgerError(f"The parents of {entrant} run in a circle: {[*walked, parent]}.")
            walked.append(parent)
        return self.entrant(walked[-1]).method

    def lines(self) -> dict[str, tuple[str, ...]]:
        """The entrants of every line, by line, in the order of the ledger."""
        found: dict[str, list[str]] = {}
        for entrant in self.entrants:
            found.setdefault(self.line(entrant.id), []).append(entrant.id)
        return {line: tuple(held) for line, held in found.items()}

    def standing(self, on: str | None = None) -> Standing:
        """Where the entrants stand after the decisions, or after those up to the day ``on``."""
        chosen: dict[str, str] = {}
        admitted: list[str] = []
        retired: list[str] = []
        configs: dict[str, int] = {}
        core_roster: tuple[str, ...] = ()
        for decision in self.decisions:
            if on is not None and decision.date > on:
                break
            if decision.action == "core-roster":
                core_roster = tuple(decision.entrants)
                continue
            for entrant in decision.entrants:
                if decision.action in ("admit", "choose"):
                    if entrant in retired:
                        retired.remove(entrant)
                    if entrant not in admitted:
                        admitted.append(entrant)
                    if decision.action == "choose":
                        chosen[self.line(entrant)] = entrant
                elif entrant not in admitted:
                    raise LedgerError(
                        f"The decision of {decision.date} ({decision.action}) is on {entrant}, which is not admitted."
                    )
                elif decision.action == "configs":
                    configs[entrant] = decision.configs
                else:
                    admitted.remove(entrant)
                    retired.append(entrant)
                    configs.pop(entrant, None)
                    chosen = {line: held for line, held in chosen.items() if held != entrant}
        return Standing(chosen, tuple(admitted), tuple(retired), configs, core_roster)

    def roster(self) -> dict[str, Method]:
        """The leaderboard as the roster of a run: the chosen entrant of every line, by method, with its configs."""
        standing = self.standing()
        return self._methods(standing.chosen.values(), standing.configs)

    def core_methods(self) -> dict[str, Method]:
        """The core roster as the roster of a run: each entrant at its default config."""
        return self._methods(self.standing().core_roster, {})

    def run_methods(self, name: str) -> dict[str, Method]:
        """The entrants of a run as its roster, each with the run's configs."""
        run = self.run(name)
        return self._methods(run.entrants, dict.fromkeys(run.entrants, run.configs))

    def protocol_method(self, method: str) -> Method | None:
        """How ``method`` runs under the protocol of the arena, at its default config.

        As the chosen entrant of the method, or else as its first entrant in the ledger: a run of a new model is
        under the protocol before a decision is on it. ``None`` for a method without an entrant.
        """
        of_method = [entrant for entrant in self.entrants if entrant.method == method]
        chosen = set(self.standing().chosen.values())
        found = [entrant for entrant in of_method if entrant.id in chosen] or of_method
        return found[0].as_method() if found else None

    def _methods(self, entrants, configs: dict[str, int]) -> dict[str, Method]:
        found = {}
        for held in entrants:
            entrant = self.entrant(held)
            if entrant.method in found:
                raise LedgerError(f"Two entrants of {entrant.method} in one roster; a roster has one per method.")
            found[entrant.method] = entrant.as_method(configs.get(held, 1))
        return found

    def extended(
        self,
        entrants: tuple[Entrant, ...] = (),
        runs: tuple[Run, ...] = (),
        decisions: tuple[Decision, ...] = (),
    ) -> Ledger:
        """The ledger with more entries after its own, such as those of a repository that keeps its own.

        The decisions are put in the order of their days, those of the ledger first on a shared day.
        """
        merged = sorted([*self.decisions, *decisions], key=lambda decision: decision.date)
        return replace(self, entrants=(*self.entrants, *entrants), runs=(*self.runs, *runs), decisions=tuple(merged))
