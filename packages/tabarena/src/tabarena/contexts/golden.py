"""Golden leaderboards, subset tables and split hashes of the pinned arenas.

The numbers TabArena-v0.1 and BeyondArena have published must not move when the code around them
changes. This module pins four things per arena in ``contexts/<arena>/golden/`` and compares each
with what the code computes today:

- Leaderboards (``leaderboard_<name>.csv``): the output of ``context.leaderboard`` on the hosted
  results of the methods listed in ``manifest.json``. The list is pinned with the snapshots,
  because every number of a leaderboard is relative to the other methods on it. A method added to
  the arena later leaves the golden as it is, and a pinned method that is no longer registered
  fails it.
- A panel (``panel_results.csv`` and ``leaderboard_panel.csv``): the result rows of a few methods
  on a small subset, committed next to their leaderboard. It runs the same computation without a
  download, so every pull request checks it.
- Subsets (``subsets.csv``): the tasks each subset predicate and shortcut of the arena selects.
- Splits (``datasets.csv`` and ``splits.csv``): the hashes of
  :mod:`tabarena.legacy.benchmark.task.split_hashes` for every dataset and outer split.

Each ``check_*`` function returns its findings as a list of lines, empty when the golden holds.
``python -P -m tabarena.tools.golden`` runs them and rewrites a golden on purpose.
"""

from __future__ import annotations

import contextlib
import functools
import io
import json
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tabarena.legacy.benchmark.task.split_hashes import DATASET_COLUMNS, SPLIT_COLUMNS, hash_task_keys, task_hashes

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from tabarena.contexts.abstract_arena_context import AbstractArenaContext
    from tabarena.legacy.benchmark.task.metadata import TabArenaTaskMetadata, TaskMetadataCollection

#: Tolerance of a leaderboard comparison: ``|actual - pinned| <= ATOL + RTOL * |pinned|``.
#: Python 3.11 with numpy 2.1 and Python 3.12 with numpy 2.5 differ by at most 2e-15 relative on
#: these leaderboards, and a snapshot is written with 12 significant digits. ``1e-9`` passes both
#: and is far below any change that would count as a different result.
RTOL = 1e-9
ATOL = 1e-12

#: Columns of ``subsets.csv`` in file order. ``kind`` and ``subset`` are the key.
SUBSET_COLUMNS = ["kind", "subset", "expression", "n_datasets", "n_tasks", "tasks_hash"]

_SUBSET_KEYS = ["kind", "subset"]
_DATASET_KEYS = ["dataset"]
_SPLIT_KEYS = ["dataset", "repeat", "fold"]
_TEXT_COLUMNS = {"kind", "subset", "expression", "dataset", "tasks_hash"} | {
    c for c in DATASET_COLUMNS + SPLIT_COLUMNS if c.endswith("_hash")
}
_VERSIONED_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn")
_MAX_LINES_PER_KIND = 20


@dataclass(frozen=True)
class GoldenArena:
    """One pinned arena: where its goldens live and what they cover.

    ``name`` is the arena's name and the name of its task preset, and ``directory`` the folder of
    its committed goldens. ``leaderboards`` maps a snapshot name to the subset expressions of that
    leaderboard (an empty tuple is every task).
    ``panel_methods`` are context method names, and ``panel_subset`` is the subset whose result
    rows are committed for them. A panel has to hold the methods the leaderboard imputes and
    calibrates with, ``RandomForest`` in both arenas and ``XGBoost`` in BeyondArena.
    """

    key: str
    name: str
    context_class: str
    directory: Path
    leaderboards: dict[str, tuple[str, ...]]
    panel_methods: tuple[str, ...]
    panel_subset: tuple[str, ...]

    def path(self, name: str) -> Path:
        """The path of one golden file of this arena."""
        return self.directory / name

    def context(self) -> AbstractArenaContext:
        """The arena context with its default roster. Built once per process."""
        return _context(self.context_class)


GOLDEN_ARENAS: dict[str, GoldenArena] = {
    "tabarena": GoldenArena(
        key="tabarena",
        name="TabArena-v0.1",
        context_class="TabArenaContext",
        directory=Path(__file__).parent / "tabarena" / "golden",
        leaderboards={"full": (), "lite": ("lite",)},
        panel_methods=(
            "AutoGluon_v150_eq_4h8c",
            "RandomForest",
            "XGBoost",
            "LinearModel",
            "TabM",
            "TabPFNv2_GPU",
            "TabICLv2",
        ),
        panel_subset=("lite",),
    ),
    "beyondarena": GoldenArena(
        key="beyondarena",
        name="BeyondArena",
        context_class="BeyondArenaContext",
        directory=Path(__file__).parent / "beyondarena" / "golden",
        leaderboards={"full": (), "core": ("core",), "core2k": ("core2k",), "lite": ("lite",)},
        panel_methods=("RandomForest", "XGBoost", "TA-TabM", "TA-TabPFN-2.6", "TabPFN-4-Plus"),
        panel_subset=("core2k", "lite"),
    ),
}


@functools.cache
def _context(context_class: str) -> AbstractArenaContext:
    from tabarena import contexts

    with _quiet():
        return getattr(contexts, context_class)()


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Drop what the leaderboard code prints, which is several pages per call."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


# ----------------------------------------------------------------------------------------- manifest


def load_manifest(arena: GoldenArena) -> dict:
    """The arena's ``manifest.json``: the pinned methods and what each snapshot was computed on."""
    return json.loads(arena.path("manifest.json").read_text())


def pinned_methods(arena: GoldenArena) -> list[str]:
    """The context method names the arena's leaderboard snapshots were computed with."""
    return list(load_manifest(arena)["methods"])


def _written_with() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    versions.update({name: importlib_metadata.version(name) for name in _VERSIONED_PACKAGES})
    return versions


# ------------------------------------------------------------------------------------- leaderboards


def load_results(arena: GoldenArena, methods: Sequence[str], *, download: str | bool = "auto") -> pd.DataFrame:
    """The hosted results of ``methods`` in this arena, read from the cache and downloaded on a miss."""
    context = arena.context()
    unregistered = sorted(set(methods) - set(context.methods))
    if unregistered:
        raise ValueError(f"{arena.name}: pinned methods that are not registered in the arena: {unregistered}")
    with _quiet():
        return context.load_results(methods=list(methods), download_results=download)


def compute_leaderboard(arena: GoldenArena, results: pd.DataFrame, subset: Sequence[str]) -> pd.DataFrame:
    """The arena's leaderboard of ``results`` on ``subset``, one row per method and sorted by method."""
    with _quiet():
        leaderboard = arena.context().leaderboard(ta_results=results, subset=list(subset) or None)
    if "method" not in leaderboard.columns:
        leaderboard = leaderboard.reset_index()
    return leaderboard.sort_values("method").reset_index(drop=True)


def scope_counts(arena: GoldenArena, results: pd.DataFrame, subset: Sequence[str]) -> dict[str, int]:
    """How many result rows, datasets and tasks of ``results`` fall into ``subset``."""
    scoped = arena.context().subset_results(results, subset=list(subset)) if subset else results
    return {
        "result_rows": len(scoped),
        "datasets": int(scoped["dataset"].nunique()),
        "tasks": len(scoped[["dataset", "fold"]].drop_duplicates()),
    }


def write_leaderboard(path: Path, leaderboard: pd.DataFrame) -> None:
    """Write a snapshot with 12 significant digits and LF line ends, so that a diff shows real changes only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def read_leaderboard(path: Path) -> pd.DataFrame:
    """Read a snapshot. Only an empty field is missing, so a method named ``NA`` stays text."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""], float_precision="round_trip")


def compare_leaderboards(pinned: pd.DataFrame, actual: pd.DataFrame, *, what: str) -> list[str]:
    """Differences between a pinned leaderboard and a recomputed one, one line each.

    The methods, the columns and their order have to be the same. A numeric column is compared
    within :data:`RTOL` and :data:`ATOL` with missing values equal to each other, any other column
    as text.
    """
    problems = []
    pinned, actual = pinned.set_index("method"), actual.set_index("method")
    for frame, label in ((pinned, "pinned"), (actual, "recomputed")):
        if frame.index.has_duplicates:
            return [f"{what}: the {label} leaderboard lists a method twice"]
    if list(pinned.columns) != list(actual.columns):
        gone = [c for c in pinned.columns if c not in actual.columns]
        new = [c for c in actual.columns if c not in pinned.columns]
        detail = f"missing {gone}, not pinned {new}" if gone or new else "same columns in another order"
        problems.append(f"{what}: columns differ ({detail})")
    gone = sorted(pinned.index.difference(actual.index))
    new = sorted(actual.index.difference(pinned.index))
    if gone:
        problems.append(f"{what}: pinned methods missing from the leaderboard: {gone}")
    if new:
        problems.append(f"{what}: methods on the leaderboard that are not pinned: {new}")

    methods = pinned.index.intersection(actual.index)
    for column in [c for c in pinned.columns if c in actual.columns]:
        want, got = pinned.loc[methods, column], actual.loc[methods, column]
        if pd.api.types.is_numeric_dtype(want) and pd.api.types.is_numeric_dtype(got):
            want_values, got_values = want.to_numpy(dtype=float), got.to_numpy(dtype=float)
            different = ~np.isclose(got_values, want_values, rtol=RTOL, atol=ATOL, equal_nan=True)
            gap = np.where(different, np.abs(np.nan_to_num(got_values) - np.nan_to_num(want_values)), -1.0)
        else:
            want_values = want.astype(object).where(want.notna(), "").to_numpy(dtype=str)
            got_values = got.astype(object).where(got.notna(), "").to_numpy(dtype=str)
            different = want_values != got_values
            gap = different.astype(float)
        if different.any():
            worst = int(np.argmax(gap))
            problems.append(
                f"{what}: column {column!r} differs for {int(different.sum())} of {len(methods)} methods, "
                f"most for {methods[worst]!r}: {got_values[worst].item()!r} != pinned {want_values[worst].item()!r}"
            )
    return problems


def check_leaderboards(arena: GoldenArena, *, download: str | bool = "auto") -> list[str]:
    """Recompute every pinned leaderboard of the arena from the hosted results and compare."""
    manifest = load_manifest(arena)
    results = load_results(arena, manifest["methods"], download=download)
    problems = []
    for name, subset in arena.leaderboards.items():
        what = f"{arena.name} leaderboard {name!r}"
        counts = scope_counts(arena, results, subset)
        pinned_counts = {k: manifest["leaderboards"][name][k] for k in counts}
        if counts != pinned_counts:
            problems.append(f"{what}: the hosted results changed ({counts}, pinned {pinned_counts})")
        actual = compute_leaderboard(arena, results, subset)
        problems += compare_leaderboards(read_leaderboard(arena.path(f"leaderboard_{name}.csv")), actual, what=what)
    return problems


def refresh_leaderboards(
    arena: GoldenArena, *, repin_methods: bool = False, download: str | bool = "auto"
) -> list[str]:
    """Rewrite the arena's leaderboard snapshots, its manifest and its panel.

    The pinned methods are kept unless ``repin_methods`` is set or no manifest exists, in which
    case the arena's current roster is pinned. Returns what changed against the previous
    snapshots, for the description of the change.
    """
    context = arena.context()
    first = not arena.path("manifest.json").exists()
    methods = sorted(context.methods) if first or repin_methods else pinned_methods(arena)
    results = load_results(arena, methods, download=download)

    changes = [] if first else _roster_changes(arena, methods)
    manifest = {"arena": arena.name, "methods": methods, "leaderboards": {}, "written_with": _written_with()}
    for name, subset in arena.leaderboards.items():
        path = arena.path(f"leaderboard_{name}.csv")
        leaderboard = compute_leaderboard(arena, results, subset)
        manifest["leaderboards"][name] = {"subset": list(subset), **scope_counts(arena, results, subset)}
        if path.exists():
            what = f"{arena.name} leaderboard {name!r}"
            changes += compare_leaderboards(read_leaderboard(path), leaderboard, what=what)
        write_leaderboard(path, leaderboard)
    arena.path("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return changes + refresh_panel(arena, results)


def _roster_changes(arena: GoldenArena, methods: list[str]) -> list[str]:
    before = set(pinned_methods(arena))
    added, removed = sorted(set(methods) - before), sorted(before - set(methods))
    lines = []
    if added:
        lines.append(f"{arena.name}: methods newly pinned: {added}")
    if removed:
        lines.append(f"{arena.name}: methods no longer pinned: {removed}")
    return lines


# -------------------------------------------------------------------------------------------- panel


def read_panel_results(arena: GoldenArena) -> pd.DataFrame:
    """The committed result rows of the arena's panel, with every number as it was written."""
    path = arena.path("panel_results.csv")
    return pd.read_csv(path, keep_default_na=False, na_values=[""], float_precision="round_trip")


def check_panel(arena: GoldenArena) -> list[str]:
    """Recompute the panel leaderboard from the committed result rows and compare. Needs no download."""
    actual = compute_leaderboard(arena, read_panel_results(arena), arena.panel_subset)
    pinned = read_leaderboard(arena.path("leaderboard_panel.csv"))
    return compare_leaderboards(pinned, actual, what=f"{arena.name} panel leaderboard")


def refresh_panel(arena: GoldenArena, results: pd.DataFrame) -> list[str]:
    """Rewrite the panel's result rows from ``results`` and its leaderboard from the rows as written.

    The leaderboard is computed from the file as it reads back, and has to match the one computed
    from the rows in memory, so that the CSV form provably carries everything the leaderboard uses.
    """
    rows = results[results["ta_name"].isin(arena.panel_methods)]
    rows = arena.context().subset_results(rows, subset=list(arena.panel_subset))
    absent = sorted(set(arena.panel_methods) - set(rows["ta_name"]))
    if absent:
        raise ValueError(f"{arena.name}: panel methods without results on {list(arena.panel_subset)}: {absent}")
    in_memory = compute_leaderboard(arena, rows, arena.panel_subset)

    path = arena.path("leaderboard_panel.csv")
    changes = []
    rows = rows.dropna(axis="columns", how="all").sort_values(["method", "dataset", "fold"])
    rows.to_csv(arena.path("panel_results.csv"), index=False, lineterminator="\n")
    leaderboard = compute_leaderboard(arena, read_panel_results(arena), arena.panel_subset)
    lossy = compare_leaderboards(in_memory, leaderboard, what=f"{arena.name} panel after the CSV round trip")
    if lossy:
        raise ValueError("\n".join(lossy))
    if path.exists():
        changes = compare_leaderboards(read_leaderboard(path), leaderboard, what=f"{arena.name} panel leaderboard")
    write_leaderboard(path, leaderboard)
    return changes


# ------------------------------------------------------------------------------------------ subsets


def compute_subsets(arena: GoldenArena) -> pd.DataFrame:
    """The tasks every subset predicate and shortcut of the arena selects, as :data:`SUBSET_COLUMNS` rows.

    A task is a ``(dataset, split)`` pair of the arena's task grid. Membership is evaluated with
    ``context.subset_results``, the call a leaderboard filters its results with.
    """
    context = arena.context()
    grid = context.task_metadata_collection.task_grid()
    tasks = pd.DataFrame({"dataset": grid["dataset"], "fold": grid["split"]}).drop_duplicates()
    subsets = [("predicate", name, [name]) for name in context.subset_predicates]
    subsets += [("shortcut", name, list(expressions)) for name, expressions in context.subset_shortcuts.items()]
    rows = []
    for kind, name, expressions in subsets:
        selected = context.subset_results(tasks, subset=expressions) if expressions else tasks
        rows.append(
            {
                "kind": kind,
                "subset": name,
                "expression": " & ".join(expressions),
                "n_datasets": int(selected["dataset"].nunique()),
                "n_tasks": len(selected),
                "tasks_hash": hash_task_keys(zip(selected["dataset"], selected["fold"], strict=True)),
            }
        )
    return pd.DataFrame(rows, columns=SUBSET_COLUMNS)


def check_subsets(arena: GoldenArena) -> list[str]:
    """Compare the arena's subsets with ``subsets.csv``. Needs no download."""
    pinned = read_table(arena.path("subsets.csv"))
    return compare_tables(pinned, compute_subsets(arena), keys=_SUBSET_KEYS, what=f"{arena.name} subset")


def refresh_subsets(arena: GoldenArena) -> list[str]:
    """Rewrite ``subsets.csv`` and return what changed."""
    return _rewrite_table(arena, "subsets.csv", compute_subsets(arena), keys=_SUBSET_KEYS, what="subset")


# ------------------------------------------------------------------------------------------- splits


def task_collection(arena: GoldenArena, datasets: Sequence[str] | None = None) -> TaskMetadataCollection:
    """A new instance of the arena's task collection, restricted to ``datasets`` when given."""
    from tabarena.legacy.benchmark.task.metadata import TaskMetadataCollection

    collection = TaskMetadataCollection.from_preset(arena.name)
    return collection if datasets is None else collection.subset_tasks(dataset_names=list(datasets))


def smallest_datasets(arena: GoldenArena, n: int) -> list[str]:
    """The ``n`` pinned datasets with the fewest rows, ties broken by name: a cheap, fixed sample."""
    pinned = read_table(arena.path("datasets.csv"))
    return pinned.sort_values(["n_rows", "dataset"])["dataset"].head(n).tolist()


def _hash_task(item: tuple[str, TabArenaTaskMetadata, list[tuple[int, int]]]) -> tuple[dict, list[dict]]:
    from tabarena.legacy.benchmark.task.spec import task_spec_from_task_id_str

    dataset, task_metadata, splits = item
    with _quiet():
        task = task_spec_from_task_id_str(task_metadata.task_id_str).with_task_metadata(task_metadata).load()
    return task_hashes(task, dataset=dataset, splits=splits)


def compute_splits(
    arena: GoldenArena, *, datasets: Sequence[str] | None = None, workers: int = 1, download: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hash the arena's tasks as they load on this machine.

    Returns the :data:`~tabarena.legacy.benchmark.task.split_hashes.DATASET_COLUMNS` and
    :data:`~tabarena.legacy.benchmark.task.split_hashes.SPLIT_COLUMNS` tables of ``datasets`` (every
    dataset when ``None``), with the outer splits the arena's task collection lists for each.
    Tasks are loaded the way a benchmark run loads them. With ``download`` the collection is
    materialized first, which fetches what the task cache does not hold: about 1 GB from OpenML
    for all of TabArena-v0.1, and 11 GB from Hugging Face plus 21 GB of converted tasks for all of
    BeyondArena. Without it a BeyondArena task that is not in the cache fails to load. ``workers``
    processes hash in parallel, each holding one task in memory at a time.
    """
    collection = task_collection(arena, datasets)
    if download:
        with _quiet():
            collection = collection.materialize()
    splits: dict[str, list[tuple[int, int]]] = {}
    for dataset, fold, repeat in collection.dataset_fold_repeats():
        splits.setdefault(dataset, []).append((repeat, fold))
    by_dataset = collection.task_metadata_by_dataset()
    items = [(dataset, by_dataset[dataset], sorted(splits[dataset])) for dataset in sorted(by_dataset)]
    if workers > 1:
        # Spawned, since forking a process that already runs threads can deadlock the child.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            hashed = list(pool.map(_hash_task, items))
    else:
        hashed = [_hash_task(item) for item in items]
    dataset_rows = [dataset_row for dataset_row, _ in hashed]
    split_rows = [row for _, rows in hashed for row in rows]
    return pd.DataFrame(dataset_rows, columns=DATASET_COLUMNS), pd.DataFrame(split_rows, columns=SPLIT_COLUMNS)


def check_splits(
    arena: GoldenArena, *, datasets: Sequence[str] | None = None, workers: int = 1, download: bool = True
) -> list[str]:
    """Recompute the hashes of ``datasets`` (every dataset when ``None``) and compare with the pinned tables."""
    dataset_table, split_table = compute_splits(arena, datasets=datasets, workers=workers, download=download)
    partial = datasets is not None
    return compare_tables(
        read_table(arena.path("datasets.csv")),
        dataset_table,
        keys=_DATASET_KEYS,
        what=f"{arena.name} dataset",
        partial=partial,
    ) + compare_tables(
        read_table(arena.path("splits.csv")),
        split_table,
        keys=_SPLIT_KEYS,
        what=f"{arena.name} split",
        partial=partial,
    )


def refresh_splits(
    arena: GoldenArena, *, datasets: Sequence[str] | None = None, workers: int = 1, download: bool = True
) -> list[str]:
    """Rewrite the pinned hashes of ``datasets`` (every dataset when ``None``) and return what changed.

    With ``datasets``, the rows of the other datasets are kept as they are.
    """
    dataset_table, split_table = compute_splits(arena, datasets=datasets, workers=workers, download=download)
    changes = []
    for name, table, keys, what in (
        ("datasets.csv", dataset_table, _DATASET_KEYS, "dataset"),
        ("splits.csv", split_table, _SPLIT_KEYS, "split"),
    ):
        if datasets is not None and arena.path(name).exists():
            kept = read_table(arena.path(name))
            table = pd.concat([kept[~kept["dataset"].isin(dataset_table["dataset"])], table], ignore_index=True)
        changes += _rewrite_table(arena, name, table, keys=keys, what=what)
    return changes


def check_splits_against_metadata(arena: GoldenArena) -> list[str]:
    """Compare the pinned split tables with the arena's committed task metadata. Needs no download.

    The pinned tables have to hold exactly the datasets and outer splits of the task collection,
    with the rows and features the metadata states for each dataset. A split's train and test rows
    have to be within one row of the stated counts: the TabArena-v0.1 metadata states two thirds
    and one third of the rows for every fold, and the folds differ by a row. This ties the hashes
    to the task list a run is planned from, on every pull request and without the task data.
    """
    tasks = task_collection(arena).tasks
    stated_datasets = pd.DataFrame(
        {(t.tabarena_task_name, int(t.num_instances), int(t.num_features)) for t in tasks},
        columns=["dataset", "n_rows", "n_features"],
    )
    pinned_datasets = read_table(arena.path("datasets.csv"))[stated_datasets.columns]
    what = f"{arena.name} dataset in the task metadata"
    problems = compare_tables(pinned_datasets, stated_datasets, keys=_DATASET_KEYS, what=what)

    stated_splits = pd.DataFrame(
        [
            (t.tabarena_task_name, split.repeat, split.fold, split.num_instances_train, split.num_instances_test)
            for t in tasks
            for split in t.splits_metadata.values()
        ],
        columns=[*_SPLIT_KEYS, "num_instances_train", "num_instances_test"],
    )
    pinned_splits = read_table(arena.path("splits.csv"))
    what = f"{arena.name} split in the task metadata"
    problems += compare_tables(pinned_splits[_SPLIT_KEYS], stated_splits[_SPLIT_KEYS], keys=_SPLIT_KEYS, what=what)
    merged = pinned_splits.merge(stated_splits, on=_SPLIT_KEYS)
    off = (merged["n_train"] - merged["num_instances_train"]).abs().ge(1) | (
        merged["n_test"] - merged["num_instances_test"]
    ).abs().ge(1)
    for row in merged[off].head(_MAX_LINES_PER_KIND).to_dict("records"):
        key = ", ".join(f"{k}={row[k]}" for k in _SPLIT_KEYS)
        stated = f"train {round(row['num_instances_train'], 2)} and test {round(row['num_instances_test'], 2)}"
        problems.append(
            f"{what} states other row counts ({key}): {stated}, pinned {row['n_train']} and {row['n_test']}"
        )
    if off.sum() > _MAX_LINES_PER_KIND:
        problems.append(f"... and {int(off.sum()) - _MAX_LINES_PER_KIND} more lines like the one above")
    return problems


# ------------------------------------------------------------------------------------------- tables


def read_table(path: Path) -> pd.DataFrame:
    """Read a pinned table. Names and hashes stay text, so a hash made of digits is not read as a number."""
    header = pd.read_csv(path, nrows=0).columns
    text = {column: str for column in header if column in _TEXT_COLUMNS}
    return pd.read_csv(path, dtype=text, keep_default_na=False, na_values=[])


def write_table(path: Path, table: pd.DataFrame, *, keys: list[str]) -> None:
    """Write a pinned table sorted by its key, so that a diff lists the changed rows only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.sort_values(keys).to_csv(path, index=False, lineterminator="\n")


def compare_tables(
    pinned: pd.DataFrame, actual: pd.DataFrame, *, keys: list[str], what: str, partial: bool = False
) -> list[str]:
    """Differences between a pinned table and a recomputed one, one line each.

    Rows are matched on ``keys`` and every other column has to be equal. A row of ``actual`` that
    is not pinned is reported. A pinned row that ``actual`` lacks is reported unless ``partial``
    is set, which is how a recomputation over some datasets is compared with the full table. Each
    kind of finding is cut off after a number of lines, with the count of the rest.
    """

    def key_of(row: dict) -> str:
        return ", ".join(f"{k}={row[k]}" for k in keys)

    presence = actual[keys].merge(pinned[keys], on=keys, how="outer", indicator=True).sort_values(keys)
    unpinned = presence[presence["_merge"] == "left_only"].to_dict("records")
    missing = [] if partial else presence[presence["_merge"] == "right_only"].to_dict("records")
    findings = [
        [f"{what} not pinned: {key_of(row)}" for row in unpinned],
        [f"pinned {what} missing: {key_of(row)}" for row in missing],
        [],
    ]
    values = [c for c in pinned.columns if c not in keys]
    for row in actual.merge(pinned, on=keys, suffixes=("", "_pinned")).sort_values(keys).to_dict("records"):
        cells = [f"{c}: {row[c]} != pinned {row[f'{c}_pinned']}" for c in values if row[c] != row[f"{c}_pinned"]]
        if cells:
            findings[-1].append(f"{what} differs ({key_of(row)}): " + "; ".join(cells))
    problems = []
    for lines in findings:
        problems += lines[:_MAX_LINES_PER_KIND]
        if len(lines) > _MAX_LINES_PER_KIND:
            problems.append(f"... and {len(lines) - _MAX_LINES_PER_KIND} more lines like the one above")
    return problems


def _rewrite_table(arena: GoldenArena, name: str, table: pd.DataFrame, *, keys: list[str], what: str) -> list[str]:
    path = arena.path(name)
    changes = []
    if path.exists():
        changes = compare_tables(read_table(path), table, keys=keys, what=f"{arena.name} {what}")
    write_table(path, table, keys=keys)
    return changes
