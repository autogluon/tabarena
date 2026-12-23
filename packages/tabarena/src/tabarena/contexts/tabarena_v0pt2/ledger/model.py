"""What a ledger is made of: entrants, runs, decisions, and how they fold into a leaderboard.

:mod:`tabarena.contexts.tabarena_v0pt2.arena.ledger` holds the ledger of TabArena-v0.2 itself. This module has
no entry of it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from typing import TYPE_CHECKING, Any, Literal

from tabarena.contexts.tabarena_v0pt2.run_config import DECISION_VALIDATION, VALIDATION, Method

if TYPE_CHECKING:
    from data_foundry.task import TaskSpec

ENTRANT_ID = re.compile(r"(?P<method>[^@\s]+)@(?P<date>\d{4}-\d{2}-\d{2})(?P<letter>[a-z]?)")
"""An entrant id: the method, the day the entrant was defined, and a letter for a second one of that day."""
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
"""What can name a run: the name is in the keys of its results and in its launches."""
RunKind = Literal["datasets", "model", "study"]
RUN_KINDS: tuple[str, ...] = ("datasets", "model", "study")
Action = Literal["admit", "choose", "retire", "configs", "core-roster", "post-hoc"]
ACTIONS: tuple[str, ...] = ("admit", "choose", "retire", "configs", "core-roster", "post-hoc")
POST_PLACES = ("calibration", "decision")
"""The places of the pipeline whose elements a leaderboard applies when it reads results (``post-hoc``)."""
State = Literal["candidate", "admitted", "chosen", "retired"]


class LedgerError(ValueError):
    """The entries of a ledger do not fit together."""


@dataclass(frozen=True)
class Scope:
    """A part of the datasets, by a rule over tasks: where an entrant differs from its parent.

    Args:
        name: The name an entrant states.
        about: Which tasks the scope holds, in a few words.
        on: Whether a task is in the scope; it reads the task spec only.
    """

    name: str
    about: str
    on: Callable[[TaskSpec], bool] = field(compare=False)


@dataclass(frozen=True)
class Entrant:
    """A method as it enters the arena: a registry method at one version of its history, with its pipeline.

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
        pipeline: Other pipeline elements the entrant replaces, by element name
            (:data:`~tabarena.contexts.tabarena_v0pt2.run_config.OTHER_ELEMENTS`); ``None`` switches a stage off.
        scope: The scope of the ledger the entrant runs on, for an entrant that differs from its parent on a part
            of the datasets only. Outside its scope its results are its parent's, which holds when the checks of
            :func:`~tabarena.contexts.tabarena_v0pt2.ledger.read.scope_faults` pass. ``None`` for an entrant that
            runs on every dataset.
        decision_validation: For an entrant whose ``validation`` is ``None``: its validation on a task where a
            decision threshold can change the error.
            :data:`~tabarena.contexts.tabarena_v0pt2.run_config.DECISION_VALIDATION` for the config's own, an
            element, or ``None`` for one fit on all sampled rows there too.
    """

    id: str
    version: str
    validation: Any = VALIDATION
    parent: str | None = None
    note: str = ""
    pipeline: Mapping[str, Any] = field(default_factory=dict)
    scope: str | None = None
    decision_validation: Any = DECISION_VALIDATION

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
        return Method(
            configs=configs,
            validation=self.validation,
            pipeline=dict(self.pipeline),
            decision_validation=self.decision_validation,
        )


@dataclass(frozen=True)
class Answer:
    """What the maintainers read from a run: the answer to its question and what follows from it.

    Args:
        date: The day the run was answered.
        text: The answer to the run's question and what is done with it, such as which entrants keep the change
            and which do not.
        evidence: The numbers the answer rests on: the comparison per entrant, its Elo and errors.
        decided_by: Who answered. A person, never a rule or a program.
    """

    date: str
    text: str
    evidence: str = ""
    decided_by: str = "maintainers"

    def __post_init__(self) -> None:
        date.fromisoformat(self.date)
        if not self.text.strip() or not self.decided_by.strip():
            raise LedgerError(f"The answer of {self.date} states what was found and who answered.")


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
        splits: A split set of the arena. ``full`` is for a ``datasets`` run; every other run is on ``core``, or on
            ``lite`` as a pilot.
        configs: The configs of every entrant, counted from its default.
        datasets: The datasets of the splits the run is on; all of them when ``None``. Entrants with a scope run
            on those of them inside it.
        scope: A scope of the ledger whose datasets alone the run is on, for entrants without a scope of their
            own: the run of the items that a change of the protocol changes, such as the validation a model
            without one gets where a decision threshold can change the error. Its results are the entrants' own.
        answer: What the run found, once the maintainers have read its results; ``None`` while the run is open.
    """

    name: str
    kind: RunKind
    question: str
    entrants: tuple[str, ...]
    splits: str = "core"
    configs: int = 1
    datasets: tuple[str, ...] | None = None
    scope: str | None = None
    answer: Answer | None = None

    def __post_init__(self) -> None:
        if RUN_NAME.fullmatch(self.name) is None:
            raise LedgerError(f"A run is named with letters, digits, '.', '_' and '-'; not {self.name!r}.")
        if self.kind not in RUN_KINDS:
            raise LedgerError(f"The run {self.name} is of no kind {self.kind!r}; a run is one of {RUN_KINDS}.")
        if self.configs < 1 or not self.entrants or not self.question.strip():
            raise LedgerError(f"The run {self.name} needs a question, an entrant and at least the default config.")
        if self.kind == "datasets" and (self.splits, self.configs) != ("full", 1):
            raise LedgerError(
                f"The run {self.name} gives datasets their core counts: the default config on the full splits."
            )


@dataclass(frozen=True)
class Decision:
    """A call a maintainer made on the leaderboard, with what it was made on.

    Args:
        date: The day of the decision.
        action: ``admit`` puts entrants into the view of their line. ``choose`` makes each the row of its line on
            the leaderboard, in place of the entrant that was. ``retire`` takes entrants off both. ``configs`` sets
            the configs an admitted entrant has on the leaderboard. ``core-roster`` names the entrants the core
            split counts are computed from. ``post-hoc`` sets the calibration and the decision rule applied to
            the stored predictions of every entrant of the lines of admitted entrants when they are read, in place
            of the config's (:attr:`~tabarena.contexts.tabarena_v0pt2.run_config.RunConfig.post_hoc`). A decision
            that does several of these to the same entrants on the same evidence states them together, as a tuple
            in the order they apply: one call is one entry.
        entrants: The entrants the decision is on.
        evidence: What the decision was made on: the comparison and its numbers. Empty for a decision that
            follows from the answer of its run, whose evidence is then the run's (:meth:`Ledger.evidence_of`).
        run: The run of the ledger that produced the evidence, when one did.
        configs: The config count of a ``configs`` decision.
        decided_by: Who decided. A person, never a rule or a program.
        post_hoc: The elements of a ``post-hoc`` decision by place (:data:`POST_PLACES`); ``None`` in a place
            applies none there.
    """

    date: str
    action: Action | tuple[Action, ...]
    entrants: tuple[str, ...]
    evidence: str = ""
    run: str | None = None
    configs: int | None = None
    decided_by: str = "maintainers"
    post_hoc: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        date.fromisoformat(self.date)
        unknown = [action for action in self.actions if action not in ACTIONS]
        if unknown or not self.actions or len(set(self.actions)) < len(self.actions):
            raise LedgerError(f"A decision is one or more of {ACTIONS}, each once; not {self.action!r}.")
        if "retire" in self.actions and len(self.actions) > 1:
            raise LedgerError(f"A decision that retires entrants does nothing else to them ({self.date}).")
        if not self.entrants or not self.decided_by.strip():
            raise LedgerError(f"The decision of {self.date} ({self.action}) names entrants and who decided.")
        if not self.evidence.strip() and self.run is None:
            raise LedgerError(
                f"The decision of {self.date} ({self.action}) states its evidence, or names the answered run it "
                "follows from."
            )
        stated = self.configs is not None
        if ("configs" in self.actions) != stated or (stated and self.configs < 1):
            raise LedgerError(f"A configs decision states the config count, and no other decision does ({self.date}).")
        stated = self.post_hoc is not None
        if ("post-hoc" in self.actions) != stated or (stated and not set(self.post_hoc) <= set(POST_PLACES)):
            raise LedgerError(
                f"A post-hoc decision states its elements by place, of {POST_PLACES}, and no other decision does "
                f"({self.date})."
            )

    @property
    def actions(self) -> tuple[str, ...]:
        """What the decision does, in the order it applies."""
        return (self.action,) if isinstance(self.action, str) else tuple(self.action)


@dataclass(frozen=True)
class Standing:
    """Where the entrants of a ledger stand after its decisions.

    Attributes:
        chosen: The entrant on the leaderboard of every line that has one, by line.
        admitted: The entrants in the view of their line, the chosen ones included, in the order they came in.
        retired: The entrants a decision took off.
        configs: The configs an admitted entrant has on the leaderboard, where a decision set them.
        core_roster: The entrants the core split counts are computed from.
        post_hoc: The calibration and the decision rule a decision set for a line, by line and place.
    """

    chosen: dict[str, str] = field(default_factory=dict)
    admitted: tuple[str, ...] = ()
    retired: tuple[str, ...] = ()
    configs: dict[str, int] = field(default_factory=dict)
    core_roster: tuple[str, ...] = ()
    post_hoc: dict[str, dict[str, Any]] = field(default_factory=dict)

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

    The first entrant of a method holds the method's own keys in the result store. Every later entrant of the
    method stores its results apart, under the name of the one run that holds it (:meth:`study_of`), so a
    candidate never overwrites what the leaderboard shows, and a decision moves no result.

    Raises:
        LedgerError: The entries do not fit together: an id is used twice, a parent, a scope, an entrant of a run
            or of a decision is unknown, the parents run in a circle, an entrant with a scope has no parent of its
            method, a run holds two entrants of one method, entrants of two scopes, or entrants stored apart next
            to others, an entrant stored apart is in two runs, two runs ask one question of the same entrants,
            two decisions of one day are on the same entrants, the decisions are out of order, a decision states
            no evidence and follows from no answered run, or a decision is on an entrant in a state it does not
            apply to.
    """

    entrants: tuple[Entrant, ...]
    runs: tuple[Run, ...] = ()
    decisions: tuple[Decision, ...] = ()
    scopes: tuple[Scope, ...] = ()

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
            if entrant.scope is None:
                continue
            if entrant.scope not in {scope.name for scope in self.scopes}:
                raise LedgerError(f"The scope of {entrant.id} is no scope of the ledger: {entrant.scope!r}.")
            if entrant.parent is None or self.entrant(entrant.parent).method != entrant.method:
                raise LedgerError(
                    f"{entrant.id} has a scope, so outside it its results are its parent's: it needs a parent of "
                    "its own method."
                )
        names = [run.name for run in self.runs]
        twice = sorted({found for found in names if names.count(found) > 1})
        if twice:
            raise LedgerError(f"Run names are used once; twice: {twice}.")
        for run in self.runs:
            self._known(run.entrants, f"the run {run.name}")
            methods = [self.entrant(found).method for found in run.entrants]
            if len(set(methods)) < len(methods):
                raise LedgerError(f"The run {run.name} holds two entrants of one method; a run has one per method.")
            if len({self.entrant(found).scope for found in run.entrants}) > 1:
                raise LedgerError(f"The entrants of the run {run.name} differ in their scope; a run has one.")
            if len({self.apart(found) for found in run.entrants}) > 1:
                raise LedgerError(
                    f"The run {run.name} holds entrants whose results are stored under its name next to entrants "
                    "that hold their method's own keys; a run stores its results in one place."
                )
            if run.scope is not None:
                if run.scope not in {scope.name for scope in self.scopes}:
                    raise LedgerError(f"The scope of the run {run.name} is no scope of the ledger: {run.scope!r}.")
                if self.entrant(run.entrants[0]).scope is not None:
                    raise LedgerError(f"The entrants of the run {run.name} have a scope of their own; it states none.")
        for entrant in self.entrants:
            held = [run.name for run in self.runs if entrant.id in run.entrants]
            if self.apart(entrant.id) and len(held) > 1:
                raise LedgerError(
                    f"{entrant.id} stores its results under the name of its run, so one run holds it; not {held}."
                )
        for earlier, later in zip(self.decisions, self.decisions[1:], strict=False):
            if later.date < earlier.date:
                raise LedgerError(
                    f"Decisions are listed in the order they were made; {later.date} is after {earlier.date}."
                )
        asked = [(run.question, run.entrants) for run in self.runs]
        if len(set(asked)) < len(asked):
            raise LedgerError(
                "Two runs ask the same question of the same entrants; a run that grows keeps its entry, with "
                "other splits, datasets or configs."
            )
        called = [(decision.date, decision.entrants) for decision in self.decisions]
        if len(set(called)) < len(called):
            raise LedgerError(
                "Two decisions of one day are on the same entrants; one call is one decision, with its actions "
                "as a tuple."
            )
        for decision in self.decisions:
            self._known(decision.entrants, f"the decision of {decision.date}")
            if decision.run is not None and decision.run not in names:
                raise LedgerError(f"The decision of {decision.date} names no run of the ledger: {decision.run!r}.")
            if not decision.evidence.strip() and self.run(decision.run).answer is None:
                raise LedgerError(
                    f"The decision of {decision.date} states no evidence and follows from the run {decision.run}, "
                    "which has no answer yet: answer the run, or state the evidence."
                )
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

    def evidence_of(self, decision: Decision) -> str:
        """What a decision was made on: its own evidence, or else the answer of its run and its evidence."""
        if decision.evidence.strip():
            return decision.evidence
        answer = self.run(decision.run).answer
        return " ".join(part for part in (answer.text, answer.evidence) if part.strip())

    def decisions_of(self, run: str) -> tuple[Decision, ...]:
        """The decisions that name the run ``run``, in the order they were made."""
        return tuple(decision for decision in self.decisions if decision.run == run)

    def scope(self, name: str) -> Scope:
        """The scope named ``name``.

        Raises:
            KeyError: The ledger has no such scope.
        """
        for scope in self.scopes:
            if scope.name == name:
                return scope
        raise KeyError(f"The ledger has no scope {name!r}; it has {[scope.name for scope in self.scopes]}.")

    def apart(self, entrant: str) -> bool:
        """Whether an entrant stores its results apart from its method's own keys: every entrant but the first
        of its method.
        """
        found = self.entrant(entrant)
        first = next(held for held in self.entrants if held.method == found.method)
        return first.id != found.id

    def study_of(self, entrant: str) -> str | None:
        """The study an entrant's own results are stored under.

        Empty for the first entrant of a method, whose results are the method's own keys. The name of the run
        that holds it for a later one, and ``None`` while no run does.
        """
        if not self.apart(entrant):
            return ""
        return next((run.name for run in self.runs if entrant in run.entrants), None)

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
        post_hoc: dict[str, dict[str, Any]] = {}
        for decision in self.decisions:
            if on is not None and decision.date > on:
                break
            for action in decision.actions:
                if action == "core-roster":
                    core_roster = tuple(decision.entrants)
                    continue
                for entrant in decision.entrants:
                    if action in ("admit", "choose"):
                        if entrant in retired:
                            retired.remove(entrant)
                        if entrant not in admitted:
                            admitted.append(entrant)
                        if action == "choose":
                            chosen[self.line(entrant)] = entrant
                    elif entrant not in admitted:
                        raise LedgerError(
                            f"The decision of {decision.date} ({action}) is on {entrant}, which is not admitted."
                        )
                    elif action == "configs":
                        configs[entrant] = decision.configs
                    elif action == "post-hoc":
                        line = self.line(entrant)
                        post_hoc[line] = {**post_hoc.get(line, {}), **decision.post_hoc}
                    else:
                        admitted.remove(entrant)
                        retired.append(entrant)
                        configs.pop(entrant, None)
                        chosen = {line: held for line, held in chosen.items() if held != entrant}
        return Standing(chosen, tuple(admitted), tuple(retired), configs, core_roster, post_hoc)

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

    def protocol_entrant(self, method: str) -> str | None:
        """The first entrant of ``method`` in the ledger, whose results are the method's own keys; ``None`` for a
        method without an entrant.
        """
        return next((entrant.id for entrant in self.entrants if entrant.method == method), None)

    def post_hoc(self, entrant: str, default: Mapping[str, Any]) -> dict[str, Any]:
        """The calibration and the decision rule applied to an entrant's stored predictions when they are read.

        These are ``default``, the config's, with those a decision set for the entrant's line in their place. A
        place the entrant's own pipeline states is left out: its records hold that element, fitted in the run,
        or none by the entrant's choice.

        Returns:
            The elements by place; ``None`` in a place applies none there.
        """
        found = self.entrant(entrant)
        elements = {**default, **self.standing().post_hoc.get(self.line(entrant), {})}
        return {place: element for place, element in elements.items() if place not in found.pipeline}

    def protocol_method(self, method: str) -> Method | None:
        """How the results under the own keys of ``method`` were run, at its default config.

        As the first entrant of the method in the ledger, whether a decision is on it or not: a run of a new
        model is under the protocol before a decision is on it, and a later entrant of the method stores its
        results apart (:meth:`study_of`). ``None`` for a method without an entrant.
        """
        found = next((entrant for entrant in self.entrants if entrant.method == method), None)
        return None if found is None else found.as_method()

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
        scopes: tuple[Scope, ...] = (),
    ) -> Ledger:
        """The ledger with more entries after its own, such as those of a repository that keeps its own.

        The decisions are put in the order of their days, those of the ledger first on a shared day.
        """
        merged = sorted([*self.decisions, *decisions], key=lambda decision: decision.date)
        return replace(
            self,
            entrants=(*self.entrants, *entrants),
            runs=(*self.runs, *runs),
            decisions=tuple(merged),
            scopes=(*self.scopes, *scopes),
        )
