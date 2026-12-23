"""Dataset subsets: named rules over the facts of a release's datasets, and the leaderboard on each of them.

A dataset subset is a part of the datasets that share a property, such as the tasks with a text column or the
temporal tasks with a gap before the test window. It is a rule over a table of facts with one row per dataset, never
a list of names, so a new dataset joins the subsets it belongs to by itself. The subsets of TabArena-v0.2, with
their thresholds and labels, are stated in :mod:`tabarena.contexts.tabarena_v0pt2.arena.dataset_subsets`.

This is another thing than a :class:`~tabarena.contexts.tabarena_v0pt2.splits.SplitSet` (``full``, ``core``,
``lite``), which says which outer splits of every dataset run. A leaderboard is evaluated on the splits of one of
those, and read on a dataset subset.

The facts (:data:`FACTS`) come from three places:

- what the release declares of a task: Data Foundry's datasets table and the column roles of the task spec;
- the width of the task after the feature steps of the config, which is read from the same declarations;
- what only the rows show (:func:`measure`: the share of missing cells, the class shares, the shape of a regression
  target, the step of a time column).

They are committed per release (``arena/dataset_facts.json``, read by :func:`dataset_facts`), so the subsets of a
leaderboard need neither the release's files nor a pass over its rows, and a release that moves a dataset from one
subset to another shows up as a diff of that file. Membership is the same for every method: a model's own encoder
or row limit never moves a dataset.

```text
python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets                 # every subset with its count
python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --key rows-tiny # the datasets of one subset
python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --check         # the file against the release
python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --write         # rebuild it from the release
python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --measure       # and read every row again
```
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from data_foundry.task import TaskSpec

    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2.evaluation import Evaluation
    from tabarena.pipeline.elements.features import FeatureStep

DATASET_FACTS = Path(__file__).parent / "arena" / "dataset_facts.json"
"""The facts of the datasets of the arena's release (:func:`write_facts`)."""
DECLARED = (
    "problem_type",
    "n_classes",
    "metric",
    "prediction_unit",
    "split_kind",
    "n_rows",
    "n_features",
    "n_train_max",
    "max_cardinality",
    "n_high_cardinality",
    "min_class_count",
    "grouping_context",
    "has_sample_weight",
    "has_unit",
    "domain",
)
"""The facts taken as they are from the release's datasets table."""
KINDS = ("numeric", "categorical", "datetime", "text", "smiles", "spectrum")
"""The feature kinds of a release; a dataset has ``n_<kind>`` columns of each."""
DERIVED = (
    *(f"n_{kind}" for kind in KINDS),
    "width",
    "minority",
    "group_labels",
    "has_gap",
    "reach_days",
    "can_calibrate",
    "can_threshold",
)
"""The facts computed from what the release declares: the columns of each kind, ``width`` (the columns the feature
steps of the config hand a model), ``minority`` (the rarest class's share of the rows), ``group_labels`` (whether a
grouped task has one label per group or per row), ``has_gap`` and ``reach_days`` (the gap plus the test window of a
temporal task in days; missing when its rows are ordered without a calendar), and whether a temperature
(``can_calibrate``) or a decision threshold (``can_threshold``) can change the error under the task's metric."""
MEASURED = (
    "n_columns",
    "n_two_valued",
    "missing_cell_share",
    "minority_share",
    "majority_share",
    "target_skew",
    "target_zero_share",
    "time_step_days",
)
"""The facts :func:`measure` reads from the rows of a task."""
FACTS = (*DECLARED, *DERIVED, *MEASURED)
"""Every fact of a dataset, in the order of the committed file."""
DAYS = {"minutes": 1 / 1440, "hours": 1 / 24, "days": 1.0, "weeks": 7.0, "months": 30.44, "years": 365.25}
"""The days of the units a task states a gap, a test window or a time step in."""
BOARD = ("elo", "elo+", "elo-", "rank", "winrate", "normalized-error", "imputed")
"""The columns of a leaderboard that :func:`subset_leaderboards` keeps per entry."""


class SubsetError(ValueError):
    """A catalog of dataset subsets that contradicts itself, or facts that lack what a rule reads."""


@dataclass(frozen=True)
class DatasetSubset:
    """A named part of the datasets, as a rule over their facts.

    Args:
        key: The name code and files use, ``<section>-<level>`` such as ``rows-small``.
        label: The property in plain words, such as ``1k to 10k train rows``.
        section: The heading the subset is listed under, such as ``Size``.
        rule: The datasets in the subset: from the facts table (:func:`dataset_facts`) to one boolean per row. A
            missing fact keeps a dataset out.
        about: The rule in words, with its threshold.
        group: A heading inside the section, for subsets that split one quantity (``Train rows``).
        board: Whether the subset gets a leaderboard of its own. A subset that only says which tasks a pipeline
            step can change has none.
    """

    key: str
    label: str
    section: str
    rule: Callable[[pd.DataFrame], pd.Series]
    about: str = ""
    group: str = ""
    board: bool = True

    def keeps(self, facts: pd.DataFrame) -> pd.Series:
        """Whether each dataset of ``facts`` is in the subset."""
        try:
            kept = self.rule(facts)
        except AttributeError as error:
            raise SubsetError(f"the facts lack what the subset {self.key!r} reads: {error}.") from error
        return pd.Series(kept, index=facts.index).fillna(False).astype(bool)

    def members(self, facts: pd.DataFrame) -> list[str]:
        """The names of the datasets in the subset, sorted."""
        return sorted(facts.index[self.keeps(facts)])

    def holds(self, spec: TaskSpec) -> bool:
        """Whether a task is in the subset, from its spec alone (:func:`spec_facts`), so for a task of any release.

        Raises:
            SubsetError: The rule reads a fact that only the release's table or the rows of the task show.
        """
        return bool(self.keeps(pd.DataFrame([spec_facts(spec)], index=[spec.name])).iloc[0])


def cross(first: DatasetSubset, second: DatasetSubset, *, key: str, section: str = "Size limits") -> DatasetSubset:
    """The datasets in both subsets, as a subset of its own."""
    return DatasetSubset(
        key,
        f"{first.label.split(' (')[0]} × {second.label}",
        section,
        lambda facts: first.keeps(facts) & second.keeps(facts),
        about=f"{first.label} and {second.label}",
        group=first.label,
    )


@dataclass(frozen=True)
class SubsetCatalog:
    """The dataset subsets of an arena.

    Args:
        subsets: The subsets, in the order they are listed.
        official_at: The datasets a subset needs to be official: a leaderboard on fewer says little, so such a
            subset stays in the catalog as needing data and gets no leaderboard by default.
    """

    subsets: tuple[DatasetSubset, ...]
    official_at: int = 10

    def __post_init__(self) -> None:
        keys = [subset.key for subset in self.subsets]
        twice = sorted({key for key in keys if keys.count(key) > 1})
        if twice:
            raise SubsetError(f"the catalog names {twice} more than once.")

    def __iter__(self):
        return iter(self.subsets)

    def __getitem__(self, key: str) -> DatasetSubset:
        for subset in self.subsets:
            if subset.key == key:
                return subset
        raise KeyError(f"the catalog has no dataset subset {key!r}; it has {[s.key for s in self.subsets]}.")

    def members(self, facts: pd.DataFrame) -> dict[str, list[str]]:
        """The datasets of every subset, by key."""
        return {subset.key: subset.members(facts) for subset in self.subsets}

    def table(self, facts: pd.DataFrame) -> pd.DataFrame:
        """One row per subset: ``key``, ``section``, ``group``, ``label``, ``about``, ``datasets`` (how many of
        ``facts`` it keeps) and ``official`` (whether it has a leaderboard of its own).
        """
        rows = [
            {
                "key": subset.key,
                "section": subset.section,
                "group": subset.group,
                "label": subset.label,
                "about": subset.about,
                "datasets": int(subset.keeps(facts).sum()),
                "board": subset.board,
            }
            for subset in self.subsets
        ]
        table = pd.DataFrame(rows, columns=["key", "section", "group", "label", "about", "datasets", "board"])
        return table.assign(official=table.board & (table.datasets >= self.official_at)).drop(columns="board")

    def official(self, facts: pd.DataFrame) -> list[DatasetSubset]:
        """The subsets with a leaderboard of their own: those with at least :attr:`official_at` datasets, without
        the ones that only say which tasks a step can change (:attr:`DatasetSubset.board`).
        """
        return [subset for subset in self.subsets if subset.board and subset.keeps(facts).sum() >= self.official_at]


# --- facts -------------------------------------------------------------------------------------------------------


def spec_facts(spec: TaskSpec) -> dict[str, Any]:
    """The facts of a task that its spec shows, without the release's table and without its rows."""
    from tabarena.pipeline import Temperature, threshold_can_change
    from tabarena.pipeline.post import may_be_tried

    info, roles = spec.info, spec.info.column_roles
    kinds = [kind for _, kind in info.feature_kinds or ()]
    return {
        "problem_type": info.problem_type,
        "metric": info.metric.name,
        "split_kind": info.outer.kind,
        "grouping_context": info.grouping_context,
        **{f"n_{kind}": kinds.count(kind) for kind in KINDS},
        "group_labels": roles.group_labels,
        "has_gap": info.outer.kind == "temporal" and (roles.gap or 0) > 0,
        "can_calibrate": may_be_tried(Temperature(), info),
        "can_threshold": threshold_can_change(info),
    }


def measure(spec: TaskSpec, frame: pd.DataFrame) -> dict[str, Any]:
    """The facts of a task that only its rows show (:data:`MEASURED`); a fact that does not apply is ``None``.

    Args:
        spec: The task.
        frame: Every row of the task, with its feature columns, its target and its time column.
    """
    info = spec.info
    columns = [name for name, _ in info.feature_kinds if name in frame.columns]
    features, target = frame[columns], frame[info.target]
    facts: dict[str, Any] = dict.fromkeys(MEASURED)
    facts["n_columns"] = len(columns)
    facts["n_two_valued"] = int((features.nunique(dropna=True) == 2).sum())
    facts["missing_cell_share"] = float(features.isna().to_numpy().mean()) if columns else 0.0
    if info.problem_type == "regression":
        values = target.dropna().astype(float)
        facts["target_skew"] = float(values.skew())
        facts["target_zero_share"] = float((values == 0).mean())
    else:
        shares = target.value_counts(normalize=True)
        facts["minority_share"], facts["majority_share"] = float(shares.min()), float(shares.max())
    time = info.column_roles.time
    if info.outer.kind == "temporal" and time in frame.columns:
        times = pd.Series(np.sort(frame[time].dropna().unique()))
        if pd.api.types.is_datetime64_any_dtype(times) and len(times) > 1:
            facts["time_step_days"] = float((times.diff().dropna().dt.total_seconds() / 86400).median())
    return facts


def _measure_one(job: tuple[str, str, str | None]) -> tuple[str, dict[str, Any]]:
    from data_foundry.release import get_release

    release, name, store = job
    found = get_release(release, store=store)
    spec = next(spec for spec in found.tasks() if spec.name == name)
    return name, measure(spec, found.task(name).frame())


def measure_release(context: TabArenaV0pt2Context, *, workers: int = 1) -> dict[str, dict[str, Any]]:
    """The measured facts of every dataset of the context's release. It reads every row of every task, which takes
    tens of minutes and, for the largest tasks, over 100 GB of memory per process.
    """
    jobs = [(context.release, name, context.store) for name in sorted(context.specs())]
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            return dict(pool.map(_measure_one, jobs))
    return dict(_measure_one(job) for job in jobs)


def _in_days(amount: Any, unit: Any, time_unit: Any, step_days: Any) -> float:
    """A gap or a test window in days. One stated in steps of the time column is a number of its distinct values:
    it has days when the column has a unit or a measured step, and none when the rows are only ordered.
    """
    if amount is None or pd.isna(amount):
        return 0.0 if unit is None else float("nan")
    if unit in DAYS:
        return float(amount) * DAYS[unit]
    if time_unit in DAYS:
        return float(amount) * DAYS[time_unit]
    return float(amount) * float(step_days) if step_days is not None and not pd.isna(step_days) else float("nan")


def build_facts(context: TabArenaV0pt2Context, measured: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """The facts of every dataset of the context's release, from the release and its measured facts.

    Args:
        context: The arena on a release.
        measured: The measured facts by dataset (:func:`measure_release`, or the columns :data:`MEASURED` of the
            committed facts of the same release).

    Returns:
        One row per dataset, indexed by its name, with the columns :data:`FACTS`.

    Raises:
        SubsetError: A dataset of the release has no measured facts, or a column is of a kind :data:`KINDS` lacks.
    """
    table = context.catalog().set_index("name")
    lacked = sorted(set(table.index) - set(measured))
    if lacked:
        raise SubsetError(
            f"{len(lacked)} datasets of {context.release} have no measured facts, such as {lacked[0]}: run "
            "`python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --measure`."
        )
    specs, steps = context.specs(), context.config.features
    rows = {}
    for name in table.index:
        info, found = specs[name].info, dict(measured[name])
        roles, outer = info.column_roles, info.outer
        unknown = sorted({kind for _, kind in info.feature_kinds} - set(KINDS))
        if unknown:
            raise SubsetError(f"{name} has columns of the kinds {unknown}, which the facts do not count: add them.")
        shown = spec_facts(specs[name])
        row = {fact: table.loc[name, fact] for fact in DECLARED} | {
            fact: shown[fact] for fact in DERIVED if fact in shown
        }
        row["width"] = int(steps.width(info))
        row["minority"] = table.loc[name, "min_class_count"] / table.loc[name, "n_rows"]
        row["reach_days"] = float("nan")
        if outer.kind == "temporal":
            step = found.get("time_step_days")
            gap = _in_days(roles.gap, roles.gap_unit, roles.time_unit, step)
            window = _in_days(outer.horizon, outer.horizon_unit, roles.time_unit, step)
            row["reach_days"] = (0.0 if pd.isna(gap) else gap) + window
        row.update({fact: found.get(fact) for fact in MEASURED})
        rows[name] = row
    return _typed(pd.DataFrame.from_dict(rows, orient="index", columns=list(FACTS)).sort_index())


def _typed(facts: pd.DataFrame) -> pd.DataFrame:
    """The facts with a number, a boolean or a text in every column, whatever wrote them."""
    text = ("problem_type", "metric", "prediction_unit", "split_kind", "grouping_context", "domain", "group_labels")
    flags = ("has_sample_weight", "has_unit", "has_gap", "can_calibrate", "can_threshold")
    for column in facts:
        if column in flags:
            facts[column] = facts[column].fillna(False).astype(bool)
        elif column not in text:
            facts[column] = pd.to_numeric(facts[column], errors="coerce").astype(float)
    return facts.rename_axis("name")


def write_facts(facts: pd.DataFrame, release: str, path: str | Path = DATASET_FACTS) -> Path:
    """Write the facts of a release's datasets, one line per dataset."""

    def plain(value: Any) -> Any:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return None
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, str):
            return value
        return int(value) if float(value).is_integer() else round(float(value), 6)

    lines = [
        f"  {json.dumps(name)}: " + json.dumps({fact: plain(row[fact]) for fact in FACTS})
        for name, row in facts.sort_index().iterrows()
    ]
    head = f'{{\n "release": {json.dumps(release)},\n "facts": {json.dumps(list(FACTS))},\n "datasets": {{\n'
    Path(path).write_text(head + ",\n".join(lines) + "\n }\n}\n")
    return Path(path)


def dataset_facts(path: str | Path = DATASET_FACTS, *, release: str | None = None) -> pd.DataFrame:
    """The committed facts of the datasets: one row per dataset, indexed by its name, with the columns
    :data:`FACTS`.

    Args:
        path: The file of the facts.
        release: The release the facts must be of; any when ``None``.

    Raises:
        SubsetError: The facts are of another release than ``release``.
    """
    held = json.loads(Path(path).read_text())
    if release is not None and held["release"] != release:
        raise SubsetError(
            f"{path} holds the facts of {held['release']}, not of {release}: write them with "
            "`python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --measure`."
        )
    facts = _typed(pd.DataFrame.from_dict(held["datasets"], orient="index", columns=list(FACTS)))
    facts.attrs["release"] = held["release"]
    return facts


# --- leaderboards ------------------------------------------------------------------------------------------------

_SHARED: dict[str, Any] = {}


def _board(job: tuple[str, list[str]]) -> pd.DataFrame:
    key, datasets = job
    evaluation, view, options = _SHARED["evaluation"], _SHARED["view"], _SHARED["options"]
    board = evaluation.on(datasets).leaderboard(view, **options)
    kept = [column for column in BOARD if column in board]
    return board[kept].rename_axis("method").reset_index().assign(subset=key, datasets=len(datasets))


def subset_leaderboards(
    evaluation: Evaluation,
    catalog: SubsetCatalog,
    facts: pd.DataFrame,
    *,
    keys: Sequence[str] | None = None,
    view: str = "headline",
    workers: int = 1,
    **options: Any,
) -> pd.DataFrame:
    """The leaderboard of an evaluation on each dataset subset, in one table.

    Every subset gets a leaderboard of its own: the Elo is fitted on its datasets alone and anchored at the
    reference entry of the evaluation's settings, so the numbers of a subset stay comparable across rosters and
    releases. The first rows are those of all evaluated datasets, under the subset ``all``.

    Args:
        evaluation: The evaluation of a subset of splits (:func:`tabarena.contexts.tabarena_v0pt2.evaluation.evaluate`).
        catalog: The dataset subsets.
        facts: The facts of the datasets (:func:`dataset_facts`).
        keys: The subsets to evaluate; the official ones of the catalog on the evaluated datasets when ``None``.
        view: The view of the leaderboard (``headline``).
        workers: The processes that compute leaderboards side by side.
        **options: Passed to :meth:`~tabarena.contexts.tabarena_v0pt2.evaluation.Evaluation.leaderboard`.

    Returns:
        One row per subset and entry: ``subset``, ``datasets`` (how many of the subset are evaluated), ``method``
        and the columns of :data:`BOARD`.

    Raises:
        SubsetError: An evaluated dataset has no facts, or a named subset holds no evaluated dataset.
    """
    evaluated = sorted(set(evaluation.results.dataset))
    lacked = sorted(set(evaluated) - set(facts.index))
    if lacked:
        raise SubsetError(f"{len(lacked)} evaluated datasets have no facts, such as {lacked[0]}.")
    facts = facts.loc[evaluated]
    chosen = catalog.official(facts) if keys is None else [catalog[key] for key in keys]
    jobs = [("all", evaluated)] + [(subset.key, subset.members(facts)) for subset in chosen]
    empty = [key for key, datasets in jobs if not datasets]
    if empty:
        raise SubsetError(f"the subsets {empty} hold no evaluated dataset.")
    _SHARED.update(evaluation=evaluation, view=view, options=options)
    try:
        if workers > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            fork = multiprocessing.get_context("fork")  # the evaluation is shared with the workers, not pickled
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=fork) as pool:
                boards = list(pool.map(_board, jobs))
        else:
            boards = [_board(job) for job in jobs]
    finally:
        _SHARED.clear()
    table = pd.concat(boards, ignore_index=True)
    return table[["subset", "datasets", "method", *[column for column in BOARD if column in table]]]


# --- command -----------------------------------------------------------------------------------------------------


def differences(built: pd.DataFrame, held: pd.DataFrame) -> list[str]:
    """The datasets and facts in which two fact tables differ, as lines to print."""
    lines = [f"{name}: only in the release" for name in sorted(set(built.index) - set(held.index))]
    lines += [f"{name}: only in the file" for name in sorted(set(held.index) - set(built.index))]
    for name in sorted(set(built.index) & set(held.index)):
        for fact in FACTS:
            new, old = built.loc[name, fact], held.loc[name, fact]
            same = (pd.isna(new) and pd.isna(old)) or new == old
            if not same and not (isinstance(new, float) and isinstance(old, float) and abs(new - old) < 1e-6):
                lines.append(f"{name}: {fact} is {new} in the release and {old} in the file")
    return lines


def acting_outside(context: TabArenaV0pt2Context, steps: Sequence[FeatureStep]) -> list[str]:
    """The tasks of the context's release a feature step reads or writes a column of although they are outside the
    subset it states (``acts_on``), as lines to print. An entrant that changes the step runs on that subset alone.
    """
    catalog, lines = context.config.dataset_subsets, []
    for step in steps:
        if step.acts_on is None:
            continue
        subset = catalog[step.acts_on]
        for name, spec in context.specs().items():
            if (step.consumes(spec.info) or step.adds(spec.info)) and not subset.holds(spec):
                lines.append(f"{name}: {type(step).__name__} acts on it, and it is outside {subset.key}")
    return lines


def main(argv: list[str] | None = None) -> int:
    """List the dataset subsets of the arena, or write and check the facts they read."""
    from tabarena.contexts.tabarena_v0pt2.arena.config import TabArenaV0pt2Alpha
    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context

    parser = argparse.ArgumentParser(prog="python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets")
    parser.add_argument("--key", help="Print the datasets of one subset.")
    parser.add_argument("--check", action="store_true", help="Fail when the file differs from the config's release.")
    parser.add_argument("--write", action="store_true", help="Rebuild the file from the release, rows not read again.")
    parser.add_argument("--measure", action="store_true", help="Read every task of the release, then write the file.")
    parser.add_argument("--workers", type=int, default=1, help="The processes that read tasks side by side.")
    parser.add_argument("--path", default=str(DATASET_FACTS), help="The file of the facts.")
    args = parser.parse_args(argv)
    catalog = TabArenaV0pt2Alpha.dataset_subsets
    if args.measure or args.write or args.check:
        context = TabArenaV0pt2Context()
        if args.measure:
            measured = measure_release(context, workers=args.workers)
        else:
            measured = dataset_facts(args.path)[list(MEASURED)].to_dict(orient="index")
        if args.check:  # a dataset the file lacks is a difference, not a reason to stop
            measured = {name: measured.get(name, {}) for name in context.specs()}
        built = build_facts(context, measured)
        if args.check:
            from tabarena.pipeline import GroupKey, TileText

            found = differences(built, dataset_facts(args.path, release=context.release))
            steps = [step for _, step in context.config.features.steps]
            found += acting_outside(context, [*steps, TileText(), GroupKey()])
            print("\n".join(found) or f"{args.path} holds the facts of {context.release}.")
            return 1 if found else 0
        print(
            f"the facts of the {len(built)} datasets of {context.release}: {write_facts(built, context.release, args.path)}"
        )
    facts = dataset_facts(args.path)
    if args.key:
        print("\n".join(catalog[args.key].members(facts)))
        return 0
    table = catalog.table(facts)
    print(table[["key", "section", "label", "datasets", "official"]].to_string(index=False))
    steps_only = {subset.key for subset in catalog if not subset.board}
    short = table[~table.official & ~table.key.isin(steps_only)]
    print(
        f"{len(table)} subsets on the {len(facts)} datasets of {facts.attrs['release']}: {int(table.official.sum())} "
        f"with {catalog.official_at} or more datasets, {len(short)} that need data ({', '.join(short.key)}), "
        f"{len(steps_only)} that only say what a step can change ({', '.join(sorted(steps_only))})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
