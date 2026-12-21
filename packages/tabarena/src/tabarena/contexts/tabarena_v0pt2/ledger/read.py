"""A result store read through a ledger: the results of an entrant, the leaderboard of its lines, a comparison.

The first entrant of a method holds the method's own keys in the store. A later entrant of the method stores its
results under the name of its run, and an entrant with a scope has results on the datasets of its scope alone:
outside it, its results are its parent's. :class:`Reader` puts these together, so a leaderboard can hold any
entrant in place of the chosen one of its line, which is what :meth:`Reader.compare` reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tabarena.contexts.tabarena_v0pt2.ledger.model import LedgerError
from tabarena.pipeline import FeatureSteps

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2.evaluation import Evaluation, MethodState
    from tabarena.contexts.tabarena_v0pt2.ledger.model import Entrant
    from tabarena.contexts.tabarena_v0pt2.run_config import RunConfig
    from tabarena.contexts.tabarena_v0pt2.subsets import Subset
    from tabarena.store import ResultStore

PROBE_RTOL = 1e-9
"""How far the error of an entrant on a probe split may be from its parent's, relative to it, and count as equal."""
ITEM = ["dataset", "repeat", "fold", "config"]
VIEW_COLUMNS = ("entrant", "state", "parent", "scope", "stored", "results", "entry", "elo", "against_chosen", "why")
"""The columns of :meth:`Reader.line_view`."""


def within(subset: Subset, names: Sequence[str]) -> Subset:
    """The datasets ``names`` of a subset, as a subset of the same name and splits."""
    from tabarena.contexts.tabarena_v0pt2.subsets import Subset

    inside, kept = subset.tasks, frozenset(names)
    return Subset(
        subset.name,
        tasks=lambda spec: inside(spec) and spec.name in kept,
        splits=subset.splits,
        published=subset.published,
    )


def _merged(method: str, parts: list[MethodState]) -> MethodState:
    """The state of a method whose planned items are those of ``parts``, each held by another entrant."""
    from tabarena.contexts.tabarena_v0pt2.evaluation import MethodState

    states = {part.state for part in parts}
    state = next(found for found in ("incomplete", "complete_with_exclusions", "complete") if found in states)
    return MethodState(
        method,
        state,
        planned=sum(part.planned for part in parts),
        missing=sum(part.missing for part in parts),
        open=sum(part.open for part in parts),
        excluded=pd.concat([part.excluded for part in parts], ignore_index=True),
        stale=sum(part.stale for part in parts),
        lacks=tuple(sorted({dataset for part in parts for dataset in part.lacks})),
        over_limit=sum(part.over_limit for part in parts),
    )


@dataclass
class Comparison:
    """An entrant held against the chosen entrant of its line (:meth:`Reader.compare`).

    Attributes:
        entrant: The entrant.
        line: Its line.
        against: The chosen entrant of the line; ``None`` for a line without one.
        faults: Why the entrant cannot stand on the leaderboard yet, one sentence each; empty when it can.
        entries: One row per entry variant: the entry, its Elo with the ends of its interval and its rank on the
            leaderboard as it is (``_chosen``) and with the entrant in place of the chosen one (``_entrant``), and
            ``difference``, the entrant's Elo minus the chosen one's. Empty with ``faults``.
        datasets: One row per dataset both have a default entry on: the mean error of the two, ``difference``
            (the entrant's minus the chosen one's, below zero when the entrant is better) and ``own``, whether
            the entrant's error there is of its own results and not its parent's.
        recommendation: What the numbers recommend. The decision is a maintainer's.
    """

    entrant: str
    line: str
    against: str | None
    faults: tuple[str, ...]
    entries: pd.DataFrame
    datasets: pd.DataFrame
    recommendation: str

    def text(self) -> str:
        """The comparison as the lines a command prints."""
        lines = [f"{self.entrant} (line {self.line}) against {self.against or 'no chosen entrant'}"]
        lines += [f"  cannot stand on the leaderboard yet: {fault}" for fault in self.faults]
        with pd.option_context(
            "display.width", 200, "display.max_columns", None, "display.float_format", "{:.4g}".format
        ):
            if len(self.entries):
                lines += ["", self.entries.dropna(axis="columns", how="all").to_string(index=False)]
            if len(self.datasets):
                own = self.datasets[self.datasets.own]
                better, worse = int((own.difference < 0).sum()), int((own.difference > 0).sum())
                lines += [
                    "",
                    f"default entry on the datasets with results of its own ({len(own):,}): lower error on "
                    f"{better:,}, higher on {worse:,}, equal on {len(own) - better - worse:,}.",
                ]
        return "\n".join([*lines, "", self.recommendation])


class Reader:
    """The results of a ledger's entrants in a result store, on one subset.

    Args:
        config: The config with the ledger.
        store: The result store of the arena.
        subset: A subset of the arena; the config's when ``None``.
        workers: The datasets of an entrant whose entries are computed at one time
            (:meth:`TabArenaV0pt2Context.entries`).
    """

    def __init__(self, config: type[RunConfig], store: ResultStore, *, subset: str | None = None, workers: int = 1):
        if config.ledger is None:
            raise ValueError(f"{config.__name__} has no ledger.")
        self.config, self.ledger, self.store = config, config.ledger, store.of_study("")
        self.subset_name, self.workers = subset or config.subset, workers
        self.standing = self.ledger.standing()
        self._contexts: dict[int, TabArenaV0pt2Context] = {}
        self._states: dict[tuple, MethodState] = {}
        self._entries: dict[tuple, pd.DataFrame] = {}
        self._evaluations: dict[tuple, Evaluation] = {}

    # ------------------------------------------------------------------------------------------- one entrant
    def context(self, entrant: str | None = None) -> TabArenaV0pt2Context:
        """The arena with the config count an entrant has on the leaderboard; the default config without one."""
        from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context

        count = 1 if entrant is None else self.standing.configs.get(entrant, 1)
        if count not in self._contexts:
            self._contexts[count] = TabArenaV0pt2Context(self.config.release, n_configs=count)
        return self._contexts[count]

    def datasets(self) -> list[str]:
        """The datasets of the subset."""
        return [spec.name for spec in self.context().tasks(self.subset_name)]

    def own_datasets(self, entrant: str) -> list[str]:
        """The datasets of the subset an entrant has results of its own on: those of its scope, or all of them."""
        scope = self.ledger.entrant(entrant).scope
        specs = self.context().tasks(self.subset_name)
        return [spec.name for spec in specs if scope is None or self.ledger.scope(scope).on(spec)]

    def side(self, entrant: str) -> ResultStore | None:
        """The store an entrant's own results are read from; ``None`` while no run holds the entrant."""
        study = self.ledger.study_of(entrant)
        return None if study is None else self.store.of_study(study)

    def uploaded(self, entrant: str) -> bool:
        """Whether the store holds an upload of an entrant's own results."""
        side = self.side(entrant)
        if side is None:
            return False
        try:
            side.live(self.ledger.entrant(entrant).method)
        except FileNotFoundError:
            return False
        return True

    def _own_state(self, entrant: str, names: tuple[str, ...], asked: str | None = None) -> MethodState:
        """The state of an entrant's own results on some datasets, at the config count of ``asked``: the entrant
        that is read, which is the entrant itself or one that takes these results as its parent's.
        """
        from tabarena.contexts.tabarena_v0pt2.evaluation import MethodState

        context, method, side = self.context(asked or entrant), self.ledger.entrant(entrant).method, self.side(entrant)
        subset = within(context.subset(self.subset_name), names)
        if not self.uploaded(entrant):  # no run holds the entrant, or its run has no upload
            planned = len(context.planned(method, subset))
            none = pd.DataFrame(columns=[*ITEM, "signature", "class"])
            return MethodState(method, "incomplete", planned, missing=planned, open=0, excluded=none)
        return context.state(side, method, subset=subset)

    def _own_entries(self, entrant: str, names: tuple[str, ...], asked: str | None = None) -> pd.DataFrame:
        """The entries of an entrant's own results on some datasets, at the config count of ``asked``. Its
        records are read with the calibration and the decision rule the config and the ledger give the entrant
        (:meth:`RunConfig.post_hoc_of`).
        """
        context, method = self.context(asked or entrant), self.ledger.entrant(entrant).method
        found = context.entries(
            self.side(entrant),
            method,
            subset=self.subset_name,
            datasets=list(names),
            workers=self.workers,
            post=self.config.post_hoc_of(method, asked or entrant),
        )
        return found.assign(entrant=entrant)

    def _parts(self, entrant: str, names: tuple[str, ...]) -> list[tuple[str, tuple[str, ...]]]:
        """Which entrant holds the results of ``entrant`` on each of ``names``: itself in its scope, then its
        parent, and so on.
        """
        own = set(self.own_datasets(entrant))
        inside = tuple(name for name in names if name in own)
        outside = tuple(name for name in names if name not in own)
        parts = [(entrant, inside)] if inside else []
        if outside:
            parts += self._parts(self.ledger.entrant(entrant).parent, outside)
        return parts

    def state(self, entrant: str) -> MethodState:
        """Where an entrant stands against its plan on the subset: its own results in its scope, its parent's
        outside it.
        """
        names = tuple(self.datasets())
        parts = self._parts(entrant, names)
        key = (entrant, names)
        if key not in self._states:
            states = [self._own_state(holder, held, entrant) for holder, held in parts]
            method = self.ledger.entrant(entrant).method
            self._states[key] = states[0] if len(states) == 1 else _merged(method, states)
        return self._states[key]

    def entries(self, entrant: str, *, check: bool = True) -> pd.DataFrame:
        """The leaderboard entries of an entrant on the subset, each row with the ``entrant`` whose results it is.

        Args:
            entrant: The entrant.
            check: Refuse an entrant with a scope whose results cannot be read as one with its parent's.

        Raises:
            LedgerError: ``check`` is set and :meth:`scope_faults` names a fault.
        """
        if check:
            faults = self.scope_faults(entrant)
            if faults:
                raise LedgerError(f"{entrant} is not read as one with its parent: " + " ".join(faults))
        return self._combined(entrant, tuple(self.datasets()))

    def _combined(self, entrant: str, names: tuple[str, ...]) -> pd.DataFrame:
        key = (entrant, names)
        if key not in self._entries:
            frames = [self._own_entries(holder, held, entrant) for holder, held in self._parts(entrant, names)]
            self._entries[key] = pd.concat(frames, ignore_index=True)
        return self._entries[key]

    def scope_faults(self, entrant: str) -> list[str]:
        """Why the results of an entrant with a scope are not read as one with its parent's, one sentence each.

        Outside its scope an entrant has no results, and its parent's stand in. That holds when the two are the
        same code and the entrant's change does nothing outside the scope. The first is the method version. The
        second is measured: the run of the entrant is also on probe datasets outside the scope, and the
        entrant's errors there equal its parent's (to :data:`PROBE_RTOL`). An entrant that fails either is
        held against its parent on its scope alone, or runs on every dataset without a scope.

        An entrant without a scope has no fault, and neither has one whose parent has one of its own.
        """
        found = self.ledger.entrant(entrant)
        if found.scope is None:
            return []
        parent = self.ledger.entrant(found.parent)
        faults = self.scope_faults(parent.id)
        if faults:
            return [f"Its parent {parent.id} has faults of its own: {' '.join(faults)}"]
        if found.version != parent.version:
            return [
                f"It runs version {found.version} of {found.method} and its parent version {parent.version}, so "
                "outside its scope its results are not its parent's."
            ]
        run = next((run for run in self.ledger.runs if entrant in run.entrants), None)
        own = set(self.own_datasets(entrant))
        probes = tuple(name for name in (run.probes if run else ()) if name in self.datasets() and name not in own)
        if not probes:
            return ["Its run names no probe dataset outside its scope, so nothing shows that it changes nothing there."]
        if self._own_state(entrant, probes).state == "incomplete":
            return [f"Its run has not finished on its probe datasets {list(probes)}."]
        at = ["method", "dataset", "fold"]
        mine = self._own_entries(entrant, probes).set_index(at).metric_error.astype(float)
        theirs = self._combined(parent.id, probes).set_index(at).metric_error.astype(float)
        both = pd.concat([mine.rename("entrant"), theirs.rename("parent")], axis=1, join="inner")
        apart = both[~np.isclose(both.entrant, both.parent, rtol=PROBE_RTOL, atol=0.0, equal_nan=True)]
        if len(both) < len(mine):
            faults.append(f"Its parent has no entry on {len(mine) - len(both):,} of its probe entries.")
        if len(apart):
            (entry, dataset, fold), row = apart.index[0], apart.iloc[0]
            faults.append(
                f"On {len(apart):,} of {len(both):,} probe entries outside its scope its error is not its "
                f"parent's, the first {entry} on {dataset} split {fold}: {row.entrant:.6g} against "
                f"{row.parent:.6g}. Its change reaches past its scope."
            )
        return faults

    def record_versions(self, entrant: str) -> dict[str, int]:
        """The method versions the records of an entrant's own planned items state, each with its count."""
        if not self.uploaded(entrant):
            return {}
        context, method = self.context(entrant), self.ledger.entrant(entrant).method
        subset = within(context.subset(self.subset_name), self.own_datasets(entrant))
        records = self.side(entrant).records(method, governs=True, seed_replicate=0)
        held = records.merge(context.planned(method, subset), on=ITEM)
        counts = held.method_version.fillna("").astype(str).value_counts().sort_index()
        return {version: int(count) for version, count in counts.items()}

    def version_notes(self, entrant: str) -> list[str]:
        """The records of an entrant's own results that state another version of its method than the entrant's.

        Such records count as the entrant's: a version that changed the fallback steps alone ran only the items
        that failed before it, and the records of the other items stay valid. The sentence says how many
        there are, so a version that changed what a passed item ran with is seen and its items run again.
        """
        found, counts = self.ledger.entrant(entrant), self.record_versions(entrant)
        other = {version: count for version, count in counts.items() if version != found.version}
        if not other:
            return []
        listed = ", ".join(f"{count:,} state version {version or 'none'}" for version, count in other.items())
        return [f"{entrant} runs version {found.version}; of its {sum(counts.values()):,} records, {listed}."]

    def built_on(self, entrant: str) -> str:
        """What to know about the parent of an entrant that is not on the leaderboard: empty, or a sentence when
        its parent is no longer the chosen entrant of its line.
        """
        found, line = self.ledger.entrant(entrant), self.ledger.line(entrant)
        chosen = self.standing.chosen.get(line)
        if found.parent is None or chosen in (None, entrant, found.parent):
            return ""
        if self.standing.state(entrant) == "retired":
            return ""
        return f"built on {found.parent}; the line shows {chosen}"

    # ------------------------------------------------------------------------------------------ a leaderboard
    def board(self, swap: Sequence[str] = ()) -> dict[str, str]:
        """The entrant of every line on a leaderboard: the chosen ones, with ``swap`` in place of their lines'
        (or as lines of their own).

        Raises:
            LedgerError: Two entrants of the leaderboard are of one method, so their entries would share names.
        """
        board = dict(self.standing.chosen)
        for entrant in swap:
            board[self.ledger.line(entrant)] = self.ledger.entrant(entrant).id
        methods = [self.ledger.entrant(entrant).method for entrant in board.values()]
        twice = sorted({method for method in methods if methods.count(method) > 1})
        if twice:
            raise LedgerError(
                f"Two entrants of a leaderboard are of one method, so their entries share names: {twice}."
            )
        return board

    def evaluate(self, swap: Sequence[str] = ()) -> Evaluation:
        """The evaluation of a leaderboard of the ledger (:meth:`board`) on the subset.

        Without ``swap`` this is the leaderboard of the arena. An entrant that is incomplete is in
        :attr:`Evaluation.states` and in no view, as in :meth:`TabArenaV0pt2Context.evaluate`.

        Raises:
            LedgerError: An entrant with a scope is not read as one with its parent (:meth:`scope_faults`).
            ValueError: Entrants were scored on other test rows of a split.
        """
        from tabarena.contexts.tabarena_v0pt2.evaluation import evaluate, first_apart, scored_other_rows
        from tabarena.contexts.tabarena_v0pt2.tuning import COLUMNS

        board = self.board(swap)
        key = tuple(sorted(board.items()))
        if key in self._evaluations:
            return self._evaluations[key]
        cells = self.context().cells(self.subset_name)
        datasets = set(cells.dataset)
        states = {self.ledger.entrant(entrant).method: self.state(entrant) for entrant in board.values()}
        done = [entrant for entrant in board.values() if self.state(entrant).state != "incomplete"]
        by_side: dict[str, set[str]] = {}
        for entrant in done:
            for holder, _ in self._parts(entrant, tuple(self.datasets())):
                method, side = self.ledger.entrant(holder).method, self.side(holder)
                by_side.setdefault(side.study, set()).add(method)
                self.context(entrant)._check_references(side, [method], datasets, tuning=False)
        apart = []
        for study, methods in by_side.items():
            against = self.store if study else None
            apart += scored_other_rows(
                self.store.of_study(study), sorted(methods), datasets=datasets, leaderboard=against
            )
        if apart:
            raise ValueError("The entrants of a leaderboard are scored on the same test rows:\n  " + first_apart(apart))
        frames = [self.entries(entrant).drop(columns="entrant") for entrant in done]
        entries = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(COLUMNS))
        at = pd.MultiIndex.from_frame(entries[["dataset", "fold"]])
        entries = entries[at.isin(pd.MultiIndex.from_frame(cells[["dataset", "fold"]]))]
        self._evaluations[key] = evaluate(entries, states, cells, self.config.evaluation())
        return self._evaluations[key]

    def _rows(self, swap: Sequence[str], entrant: str) -> pd.DataFrame:
        """The leaderboard rows of an entrant's entries: ``variant``, ``entry``, ``elo``, the ends of its
        interval (``low``, ``high``) and ``rank``.
        """
        from tabarena.contexts.tabarena_v0pt2.tuning import entry_parts

        method = self.ledger.entrant(entrant).method
        leaderboard = self.evaluate(swap).leaderboard("headline", partial=False)
        elo = leaderboard.elo
        ranks = elo.rank(ascending=False, method="min").astype(int)
        own = self.evaluate(swap).entries
        names = [name for name in own[own.base_method == method].method if name in elo.index]
        rows = [
            {
                "variant": " ".join(entry_parts(name, method)).strip(),
                "entry": name,
                "elo": elo[name],
                "low": elo[name] - leaderboard.loc[name, "elo-"],
                "high": elo[name] + leaderboard.loc[name, "elo+"],
                "rank": ranks[name],
            }
            for name in names
        ]
        return pd.DataFrame(rows, columns=["variant", "entry", "elo", "low", "high", "rank"])

    def why_not(self, entrant: str) -> list[str]:
        """Why an entrant cannot stand on the leaderboard of the subset yet, one sentence each."""
        faults = self.scope_faults(entrant)
        if faults:
            return faults
        state = self.state(entrant)
        if state.state == "incomplete":
            return [f"Its results are incomplete on {self.subset_name}: {state.why}."]
        if state.state == "complete_with_exclusions":
            return [f"{len(state.excluded):,} of its items are excluded, so it has imputed cells."]
        return []

    def compare(self, entrant: str) -> Comparison:
        """An entrant against the chosen entrant of its line: the leaderboard with each of the two.

        The Elo of the entrant is the one it has with the chosen entrant of its line taken off, so two entrants
        of a line never compete. The recommendation is the entrant whose best entry has the higher Elo. It is
        evidence for a decision, which a maintainer makes and writes into the ledger.
        """
        line = self.ledger.line(entrant)
        chosen = self.standing.chosen.get(line)
        faults = tuple(self.why_not(entrant))
        columns = ["variant"]
        columns += [
            f"{name}_{side}" for side in ("chosen", "entrant") for name in ("entry", "elo", "low", "high", "rank")
        ]
        entries = pd.DataFrame(columns=[*columns, "difference"])
        datasets = self._per_dataset(entrant, chosen)
        if faults:
            said = f"No recommendation: {entrant} cannot stand on the leaderboard of {self.subset_name} yet."
            return Comparison(entrant, line, chosen, faults, entries, datasets, said)
        mine = self._rows([entrant], entrant).set_index("variant").add_suffix("_entrant")
        if chosen is None or chosen == entrant:
            entries = mine.reset_index().reindex(columns=[*columns, "difference"])
            best = mine.elo_entrant.max()
            where = "is the chosen entrant of its line" if chosen else "would open the line"
            ends = "No decision is open on it." if chosen else "Admitting and choosing it is a maintainer's decision."
            said = f"{entrant} {where} {line} with an Elo of {best:.0f} (rank {int(mine.rank_entrant.min())}). {ends}"
            return Comparison(entrant, line, chosen, faults, entries, datasets, said)
        theirs = self._rows([], chosen).set_index("variant").add_suffix("_chosen")
        entries = theirs.join(mine, how="outer").reset_index()
        entries["difference"] = entries.elo_entrant - entries.elo_chosen
        best, held = mine.sort_values("elo_entrant").iloc[-1], theirs.sort_values("elo_chosen").iloc[-1]
        gain = best.elo_entrant - held.elo_chosen
        overlap = best.low_entrant <= held.high_chosen and held.low_chosen <= best.high_entrant
        if gain > 0:
            said = (
                f"{entrant} has the higher Elo ({gain:+.1f} on the best entry): the recommendation is to choose it "
                f"for the line {line} in place of {chosen}."
            )
        else:
            said = (
                f"{chosen} keeps the higher Elo ({gain:+.1f} for {entrant} on the best entry): the recommendation "
                f"is to keep it for the line {line}; {entrant} can still be admitted to the line's view."
            )
        said += " The Elo intervals of the two overlap." if overlap else " The Elo intervals of the two do not overlap."
        said += " The decision is a maintainer's, written into the ledger with this evidence."
        return Comparison(entrant, line, chosen, faults, entries[[*columns, "difference"]], datasets, said)

    def _per_dataset(self, entrant: str, chosen: str | None) -> pd.DataFrame:
        """The default entries of an entrant and of the chosen one, per dataset both have results on."""
        columns = ["dataset", "error_chosen", "error_entrant", "difference", "own"]
        if chosen is None or chosen == entrant:
            return pd.DataFrame(columns=columns)
        names = tuple(self.datasets())
        if self.scope_faults(entrant):  # held against its parent on its scope alone
            names = tuple(name for name in names if name in set(self.own_datasets(entrant)))
        try:
            sides = {"entrant": self._combined(entrant, names), "chosen": self._combined(chosen, names)}
        except FileNotFoundError:  # one of the two has no upload yet
            return pd.DataFrame(columns=columns)
        errors = {}
        for side, rows in sides.items():
            done = rows[(rows.variant == "default") & (rows.status == "ok")]
            errors[f"error_{side}"] = done.assign(e=done.metric_error.astype(float)).groupby("dataset").e.mean()
        out = pd.DataFrame(errors).dropna().reset_index()
        out["difference"] = out.error_entrant - out.error_chosen
        own = sides["entrant"]
        out["own"] = out.dataset.isin(set(own[own.entrant == entrant].dataset))
        return out[columns]

    def line_view(self, line: str) -> pd.DataFrame:
        """Every entrant of a line: its state, where its results are, and its Elo in place of the chosen one.

        Returns:
            :data:`VIEW_COLUMNS`, one row per entrant in the order of the ledger. ``entry`` and ``elo`` are of the
            entrant's best entry on the leaderboard that holds it in place of the line's chosen entrant,
            ``against_chosen`` is that Elo minus the chosen entrant's, and ``why`` says why an entrant has none.
        """
        entrants = self.ledger.lines().get(line)
        if entrants is None:
            raise KeyError(f"The ledger has no line {line!r}; it has {sorted(self.ledger.lines())}.")
        chosen = self.standing.chosen.get(line)
        rows = []
        for entrant in entrants:
            found, faults = self.ledger.entrant(entrant), self.why_not(entrant)
            row = {
                "entrant": entrant,
                "state": self.standing.state(entrant),
                "parent": found.parent or "",
                "scope": found.scope or "",
                "stored": self.ledger.study_of(entrant),
                "results": self.state(entrant).state,
                "why": " ".join(faults),
            }
            if not faults:
                best = self._rows([] if entrant == chosen else [entrant], entrant).sort_values("elo").iloc[-1]
                row |= {"entry": best.entry, "elo": best.elo}
            rows.append(row)
        view = pd.DataFrame(rows, columns=list(VIEW_COLUMNS))
        if chosen is not None and view.loc[view.entrant == chosen, "elo"].notna().all():
            view["against_chosen"] = view.elo - view.loc[view.entrant == chosen, "elo"].iloc[0]
        view["stored"] = view.stored.map(lambda study: "no run" if study is None else study or "the method's own keys")
        return view


def _steps_apart(mine: FeatureSteps, theirs: FeatureSteps) -> str:
    """The feature steps ``mine`` has and ``theirs`` has not, or has with other parameters, and those it lacks."""
    held, kept = dict(theirs.steps), dict(mine.steps)
    apart = [f"with {name} {step!r}" for name, step in mine.steps if held.get(name) != step]
    return ", ".join([*apart, *(f"without {name}" for name in held if name not in kept)])


def changes(ledger, entrant: Entrant, config: type[RunConfig]) -> str:
    """What an entrant changes against its parent, from the two entries: version, validation, elements, scope."""
    if entrant.parent is None:
        return ""
    parent = ledger.entrant(entrant.parent)
    said = []
    if entrant.method != parent.method:
        said.append(f"the method {entrant.method} in place of {parent.method}")
    elif entrant.version != parent.version:
        said.append(f"version {entrant.version} in place of {parent.version}")

    mine, theirs = (held.as_method().resolved(config.validation).overrides() for held in (entrant, parent))
    for name in sorted(set(mine) | set(theirs)):
        ours, held = mine.get(name, "as the method"), theirs.get(name, "as the method")
        if ours == held:
            continue
        if isinstance(ours, FeatureSteps):  # the steps that differ, in place of every step of the pipeline
            said.append(f"{name}: {_steps_apart(ours, held if isinstance(held, FeatureSteps) else config.features)}")
        else:
            said.append(f"{name}: {ours!r}")
    if entrant.scope is not None:
        said.append(f"on the scope {entrant.scope}")
    return "; ".join(said)
