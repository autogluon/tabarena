"""What a reader has to know before quoting a result of the leaderboard: ``arena/REPORT.md``.

The page is written from the ledger, the registry, the certificates and one result store. It names entrants of the
ledger alone, so a method that is only in the store is in no line of it.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tabarena.contexts.tabarena_v0pt2.ledger.report import _table
from tabarena.utils.training_data import UNSTATED, TrainingData

if TYPE_CHECKING:
    import pandas as pd

    from tabarena.contexts.tabarena_v0pt2.ledger.model import Entrant, Ledger
    from tabarena.contexts.tabarena_v0pt2.ledger.read import Reader
    from tabarena.contexts.tabarena_v0pt2.run_config import RunConfig
    from tabarena.store import ResultStore

REPORT_PAGE = Path(__file__).parent.parent / "arena" / "REPORT.md"
"""The page, next to the config."""
TIME_PARTS = {
    "features": ["time_features_fit_s"],
    "model fits": ["time_model_fit_s"],
    "threshold and temperature": ["time_post_s"],
}
"""The parts of the time to deploy the page gives the share of, by the columns of an entry."""


def method_training_data(method: str) -> TrainingData | None:
    """What the pretrained weights of a method were trained on.

    Returns:
        The statement of its registry entry; ``None`` for a method that has no pretrained weights; and
        :data:`~tabarena.utils.training_data.UNSTATED`, which counts as yes, for weights nobody made a statement
        on. A method registered outside TabArena states it as ``training_data`` of its class, ``None`` included.
    """
    from tabarena.method.legacy_registry import info_from_registries
    from tabarena.method.registry import method_entry

    info = info_from_registries(method)
    if info is None:
        return getattr(method_entry(method).cls, "training_data", UNSTATED)
    return info.training_data or (UNSTATED if info.prefetch_weights is not None else None)


def training_data(entrant: Entrant) -> dict[str, TrainingData]:
    """What everything pretrained in an entrant was trained on: its method, and the feature steps it replaces.

    An entrant counts as trained on real data when one of these does. It is empty for an entrant without
    pretrained weights.
    """
    found = {entrant.method: method_training_data(entrant.method)}
    features = entrant.pipeline.get("features")
    if features is not None:
        found |= {f"{name} step ({type(step).__name__})": step.training_data() for name, step in features.steps}
    return {name: stated for name, stated in found.items() if stated is not None}


def _shown(ledger: Ledger) -> list[str]:
    """The entrants of the leaderboard: the chosen ones, each with the second row of its line after it."""
    standing = ledger.standing()
    return [
        entrant
        for line, chosen in standing.chosen.items()
        for entrant in (chosen, standing.second.get(line))
        if entrant is not None
    ]


def _training_rows(ledger: Ledger, shown: list[str]) -> tuple[list[list[Any]], list[str]]:
    """The table of what is pretrained in the shown entrants and the open candidates, and the methods with no
    pretrained weights.
    """
    rows, without, seen = [], [], set()
    open_ones = [entrant.id for entrant in ledger.entrants if ledger.standing().state(entrant.id) == "candidate"]
    for found in [*shown, *open_ones]:
        entrant = ledger.entrant(found)
        stated = training_data(entrant)
        if not stated and found in shown:
            without.append(entrant.method)
        for name, data in stated.items():
            if name in seen:
                continue
            seen.add(name)
            answer = "yes" if data.trained_on_real_data else "no"
            rows.append([name, found, answer, data.source or "none", data.note])
    return rows, without


def _own_records(reader: Reader, entrant: str) -> pd.DataFrame:
    """The records behind the entries of an entrant on the splits, those its parent holds included."""
    import pandas as pd

    from tabarena.contexts.tabarena_v0pt2.ledger.read import ITEM, within

    context, frames = reader.context(entrant), []
    for holder, names in reader._parts(entrant, tuple(reader.datasets())):
        method = reader.ledger.entrant(holder).method
        planned = context.planned(method, within(context.split_set(reader.splits_name), names))
        records = reader.side(holder).records(method, governs=True, seed_replicate=0)
        frames.append(records.merge(planned[ITEM], on=ITEM))
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class Measured:
    """What the page reads of one entrant from the result store.

    Attributes:
        entrant: The entrant.
        faults: Why its results are left out; empty when it is complete.
        items: The items behind its entries.
        fallbacks: Per fallback step above 0, the datasets with an item that ran at it.
        at_fallback: The items that ran at such a step.
        seconds: The time to deploy of its default entry, summed over the splits.
        shares: The share of each part of :data:`TIME_PARTS` in it.
        versions: The records that state another version of the method than the entrant's, as a sentence.
        untimed: The datasets whose threshold or temperature was fitted before the store kept the seconds of it.
    """

    entrant: str
    faults: tuple[str, ...] = ()
    items: int = 0
    fallbacks: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    at_fallback: int = 0
    seconds: float = 0.0
    shares: tuple[float, ...] = ()
    versions: str = ""
    untimed: int = 0


def _untimed(reader: Reader, entrant: str, records: pd.DataFrame) -> int:
    """The datasets whose stored post-hoc file has no seconds for the fits in it."""
    from tabarena.store.post_hoc import post_key

    method = reader.ledger.entrant(entrant).method
    elements = {place: held for place, held in reader.config.post_hoc_of(method, entrant).items() if held is not None}
    if not elements:
        return 0
    side, key = reader.side(entrant), post_key(elements)
    files = (side.post_hoc(method, *at, key) for at in set(zip(records.dataset, records.fit_key, strict=True)))
    return sum(file is not None and "fit_s" not in file for file in files)


def measured(reader: Reader, entrant: str) -> Measured:
    """What the page reads of ``entrant`` from the store of ``reader``."""
    faults = tuple(reader.why_not(entrant))
    if faults:
        return Measured(entrant, faults)
    records = _own_records(reader, entrant)
    used = records[records.fallback.fillna(0) > 0]
    steps = {int(step): tuple(sorted(held.dataset.unique())) for step, held in used.groupby("fallback")}
    entries = reader.entries(entrant)
    done = entries[(entries.variant == "default") & (entries.status == "ok")]
    seconds = float(done.time_to_deploy_s.sum())
    shares = [float(done[columns].astype(float).fillna(0).to_numpy().sum()) for columns in TIME_PARTS.values()]
    return Measured(
        entrant,
        items=len(records),
        fallbacks=steps,
        at_fallback=len(used),
        seconds=seconds,
        shares=tuple(share / seconds if seconds else 0.0 for share in shares),
        versions=" ".join(reader.version_notes(entrant)),
        untimed=_untimed(reader, entrant, records),
    )


def _measured_apart(config: type[RunConfig], store: ResultStore, splits: str, entrant: str) -> Measured:
    from tabarena.contexts.tabarena_v0pt2.ledger.read import Reader

    return measured(Reader(config, store, splits=splits), entrant)


def _measure(reader: Reader, entrants: list[str]) -> list[Measured]:
    """:func:`measured` of every entrant, each in a process of its own with more than one worker."""
    if reader.workers == 1:
        return [measured(reader, entrant) for entrant in entrants]
    with ProcessPoolExecutor(min(reader.workers, len(entrants)), mp_context=get_context("spawn")) as pool:
        given = (reader.config, reader.store, reader.splits_name)
        return [found.result() for found in [pool.submit(_measured_apart, *given, entrant) for entrant in entrants]]


def report_page(reader: Reader, *, on: str, certificates: str | Path | None = None) -> str:
    """The page as Markdown.

    Args:
        reader: The ledger with the result store the numbers are read from.
        on: The day the page is written, as it is stated on it.
        certificates: The folder certificates are kept in; certify's default when ``None``.
    """
    from tabarena.certify.certificate import leak_faults
    from tabarena.contexts.tabarena_v0pt2.arena import prices

    config, ledger = reader.config, reader.ledger
    found = _measure(reader, _shown(ledger))
    shown, absent = [one for one in found if not one.faults], [one.entrant for one in found if one.faults]
    rows, without = _training_rows(ledger, _shown(ledger))
    lines = [
        "# What to know before you quote a result of TabArena-v0.2",
        "",
        "Written by `python -P -m tabarena.contexts.tabarena_v0pt2.ledger report --store <bucket folder>` from the",
        f"ledger and a result store, on {on}. Do not edit it by hand.",
        "",
        f"It covers the entrants of the leaderboard on the `{reader.splits_name}` splits of `{config.release}`. A",
        "finding on this page removes no method: a maintainer decides what follows from it.",
        "",
    ]
    if absent:
        lines += [f"The store holds no complete results of {', '.join(absent)}, so the numbers leave them out.", ""]

    lines += [
        "## Was it trained on real data?",
        "",
        "A model or an encoder that was trained on real data may have seen a dataset of the benchmark. The answers",
        "are the authors' statements and were not tested here. Weights without a source count as yes.",
        "",
        *_table(["Pretrained part", "First used by", "Trained on real data", "Source", "Note"], rows),
    ]
    if without:
        lines += [f"No pretrained weights: {', '.join(without)}.", ""]

    pretrained = list(dict.fromkeys(ledger.entrant(e).method for e in _shown(ledger)))
    pretrained = [name for name in pretrained if method_training_data(name) is not None]
    faults = {name: leak_faults(name, certificates, release=config.release) for name in pretrained}
    lines += [
        "## Leak checks",
        "",
        "The check for a pretrained model asks whether it predicts the test rows better when the columns are in the",
        "order they were published in, which is a sign that it has seen the table. A pass does not prove that it has",
        "not. `python -P -m tabarena.certify <method> --tier contamination --release <name@version>` runs it. A text",
        "encoder gets a memory test in its place (`python -P -m tabarena.tools.audit_encoder_memory`).",
        "",
        *_table(
            ["Model", "Finding"],
            [[name, " ".join(said.split(": python ")[0] for said in why) or "passed"] for name, why in faults.items()],
        ),
    ]

    used = [
        [
            one.entrant,
            f"{one.at_fallback:,} of {one.items:,}",
            len(set().union(*one.fallbacks.values())),
            "; ".join(f"step {step}: {', '.join(names)}" for step, names in one.fallbacks.items()),
        ]
        for one in shown
        if one.fallbacks
    ]
    needed_none = ", ".join(one.entrant for one in shown if not one.fallbacks) or "none"
    lines += [
        "## Fallback steps used",
        "",
        "A model that runs out of memory or time on a dataset runs again at its next declared fallback step, such as",
        "fewer rows or columns. Its result there is of that smaller setting and not of its default one. `ROSTER.md`",
        "has the number of steps of each entrant.",
        "",
    ]
    if used:
        lines += _table(["Entrant", "Splits at a fallback step", "Datasets", "Which"], used)
    lines += [f"Entrants that needed none: {needed_none}.", ""]
    earlier = [one for one in shown if one.versions]
    if earlier:
        lines += [
            "## Results of an earlier version",
            "",
            "A new version of a model that changes only some items runs those alone, and its other results stay valid.",
            "The note of the entrant in `ROSTER.md` says what changed.",
            "",
            *(f"- {one.versions}" for one in earlier),
            "",
        ]

    tasks = reader.context().tasks(reader.splits_name)
    threshold = [spec.name for spec in tasks if config.dataset_subsets["can-threshold"].holds(spec)]
    times = [[one.entrant, f"{one.seconds / 3600:,.1f}", *(f"{share:.1%}" for share in one.shares)] for one in shown]
    silent = [one for one in shown if one.untimed]
    untimed = []
    if silent:
        named = "every entrant" if len(silent) == len(shown) else ", ".join(one.entrant for one in silent)
        untimed = [
            f"The results of {named} were packed before the seconds of fitting the threshold and the temperature were",
            "kept, so these fits count as 0 seconds above until the results are packed again.",
            "",
        ]
    lines += [
        "## Decision threshold",
        "",
        f"A threshold can change the error on {len(threshold)} of the {len(tasks)} datasets:",
        f"{', '.join(threshold) or 'none'}. A model without an inner validation holds out a fifth of its rows there,",
        "fits the threshold on them and is then fitted again on all rows. Its times on these datasets include both fits.",
        "",
        "## Time and cost",
        "",
        "The time to deploy includes the feature steps, every fit, choosing the ensemble, and fitting the threshold",
        "and the temperature. It does not include attempts that failed before a fallback step. The seconds of a cached",
        "feature step are those of computing it once. The shares below are of the default entry, summed over the splits.",
        "",
        *_table(["Entrant", "Hours to deploy", *(part.capitalize() for part in TIME_PARTS)], times),
        *untimed,
        f"Costs use one fixed spot price per machine type, computed on {prices.PRICED} as the mean of",
        f"{prices.PRICED_OVER[0]} to {prices.PRICED_OVER[1]}: "
        + ", ".join(f"{name} at {price.usd_per_hour:g} USD per hour" for name, price in config.prices.items())
        + ".",
        "They compare methods roughly and are not what a run was billed.",
        "",
        '## What "data checked" means',
        "",
        "A result store marks an upload as data checked when every stored prediction was read back and its scores were",
        "computed again from it on the benchmark's own labels. It says that files and scores agree. It says nothing",
        "about how the model was trained or whether its authors agree with the settings.",
        "",
    ]
    return "\n".join(lines)
