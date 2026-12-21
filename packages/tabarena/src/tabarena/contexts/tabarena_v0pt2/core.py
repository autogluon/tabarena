"""The core subset of TabArena-v0.2: how many outer splits each dataset keeps.

The protocol that gives a dataset its count:

1. Run every method of the config's core roster (``RunConfig.core_methods``, the core roster of its ledger) at
   the config's settings (its default config, the default pipeline) on every outer split of the dataset, until the
   results have no imputed cell. A ``datasets`` run of the ledger plans this.
2. Compute the dataset's rank noise and its compute per split from these results, and apply :class:`CoreRule`.
3. Store the count in :data:`CORE_COUNTS`. A new dataset adds its own count and leaves the others as they are;
   computing every count again is a step of its own, as another core roster changes the noise and the compute.

The rule is BeyondArena's ``core2k`` allocation (:mod:`bencheval.split_allocation`) written per dataset. ``core2k``
adds, one at a time, the split with the largest drop in rank variance per second of compute until the benchmark
holds 2,000 splits. :class:`CoreRule` stops each dataset at a fixed price instead, so a dataset's count depends
only on its own results and no total is fixed.

Compute the counts with the command of this module, from a packed result store or from saved entries::

    python -P -m tabarena.contexts.tabarena_v0pt2.core --store <bucket folder>
    python -P -m tabarena.contexts.tabarena_v0pt2.core --entries entries.parquet --cells cells.parquet

It prints the counts and writes them with ``--write`` (new datasets only, or all of them with ``--recompute``).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    import pandas as pd

CORE_COUNTS = Path(__file__).parent / "arena" / "core_counts.json"
"""The committed split count of every dataset in the core subset, with the rule that computed them."""


@dataclass(frozen=True)
class CoreRule:
    """The number of outer splits a dataset keeps in the core subset.

    A dataset keeps the smallest ``n`` of at least ``min(floor, available)`` splits at which one more split
    removes less than ``price`` of the variance of its mean rank per machine hour,
    ``sigma**2 / (n * (n + 1) * hours) < price``, and at most every split it has. ``sigma`` is the split-to-split
    rank noise of the dataset (:func:`bencheval.split_allocation.split_noise`) and ``hours`` the mean machine
    hours of one of its splits: the time to deploy and the time to infer, summed over the methods. Roughly
    ``n ~ sigma / sqrt(price * hours)``: noisy datasets keep more splits, expensive ones fewer.

    The core holds the first ``n`` splits of a dataset, ordered by repeat and fold. With ``complete_repeats``,
    ``n`` rounds up to whole repeats, so every test row of a repeat counts once.

    Args:
        floor: The fewest splits a dataset keeps, if it has that many.
        price: The variance of the mean rank one more split has to remove per machine hour.
        complete_repeats: Round the count up to whole repeats.
    """

    floor: int = 3
    price: float = 3e-4
    complete_repeats: bool = True

    def count(self, sigma: float, hours: float, available: int, folds_per_repeat: int = 1) -> int:
        """The split count of one dataset.

        Args:
            sigma: The dataset's rank noise.
            hours: The mean machine hours of one of its splits.
            available: Its outer splits.
            folds_per_repeat: Its outer folds per repeat.
        """
        n = min(self.floor, available)
        while n < available and sigma**2 / (n * (n + 1)) >= self.price * max(hours, 1e-12):
            n += 1
        if self.complete_repeats:
            n = min(math.ceil(n / folds_per_repeat) * folds_per_repeat, available)
        return n

    def counts(self, entries: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
        """The split count of every dataset of ``cells`` from the default entries of the roster.

        Args:
            entries: One row per method and outer split with ``dataset``, ``fold`` (the position of the split),
                ``method``, ``metric_error``, ``time_to_deploy_s`` and ``time_infer_s``: the default entries of
                every roster method (``TabArenaV0pt2Context.entries``).
            cells: The outer splits (``TabArenaV0pt2Context.cells``): ``dataset``, ``repeat``, ``outer_fold``
                and ``fold``.

        Returns:
            One row per dataset: ``splits``, ``folds_per_repeat``, ``rank_noise``, ``hours_per_split`` and
            ``core``, the count.

        Raises:
            ValueError: A method lacks a score on a split of ``cells``; the rule needs every method on every split.
        """
        import pandas as pd

        from bencheval.split_allocation import per_split_ranks, split_noise

        keys = ["dataset", "fold"]
        found = entries.dropna(subset=["metric_error"]).merge(cells[keys], on=keys)
        methods = sorted(found["method"].unique())
        per_split = found.groupby(keys)["method"].nunique()
        lacking = per_split[per_split < len(methods)]
        missing = len(cells) - len(per_split)
        if missing or len(lacking):
            raise ValueError(
                f"{missing + len(lacking)} of {len(cells)} splits lack a score of some of the {len(methods)} "
                "methods; the core counts need every method on every split of a dataset."
            )
        splits = {str(d): sorted(int(f) for f in g["fold"]) for d, g in cells.groupby("dataset")}
        ranks = per_split_ranks(found, task="dataset", split="fold", method="method")
        sigma = split_noise(ranks, splits, task="dataset", split="fold", method="method")
        seconds = (
            (found["time_to_deploy_s"].fillna(0) + found["time_infer_s"].fillna(0))
            .groupby([found["dataset"], found["fold"]])
            .sum()
        )
        hours = seconds.groupby(level="dataset").mean() / 3600
        folds = cells.groupby("dataset")["outer_fold"].nunique()
        rows = [
            {
                "dataset": d,
                "splits": len(ss),
                "folds_per_repeat": int(folds[d]),
                "rank_noise": float(sigma[d]),
                "hours_per_split": float(hours[d]),
                "core": self.count(sigma[d], float(hours[d]), len(ss), int(folds[d])),
            }
            for d, ss in splits.items()
        ]
        return pd.DataFrame(rows)


def load_counts(path: str | Path = CORE_COUNTS) -> dict[str, int]:
    """The core split count of every dataset in a counts file."""
    return {name: int(row["core"]) for name, row in json.loads(Path(path).read_text())["datasets"].items()}


def write_counts(
    table: pd.DataFrame,
    rule: CoreRule,
    *,
    methods: Collection[str],
    release: str,
    path: str | Path = CORE_COUNTS,
    recompute: bool = False,
) -> list[str]:
    """Add the counts of new datasets to a counts file, or replace every count with ``recompute``.

    Args:
        table: The output of :meth:`CoreRule.counts`.
        rule: The rule that computed ``table``.
        methods: The methods whose results it read.
        release: The Data Foundry release of the results.
        path: The counts file.
        recompute: Replace every count; otherwise a dataset that has a count keeps it.

    Returns:
        The datasets whose count was written.

    Raises:
        ValueError: The file states another rule and ``recompute`` is off.
    """
    path = Path(path)
    known = json.loads(path.read_text()) if path.exists() and not recompute else {"datasets": {}}
    if known["datasets"] and known["rule"] != asdict(rule):
        raise ValueError(f"{path} holds counts of the rule {known['rule']}, not {asdict(rule)}; recompute all.")
    rows = {str(r.pop("dataset")): r for r in table.to_dict("records")}
    new = sorted(set(rows) - set(known["datasets"]))
    roster = ",".join(sorted(methods))
    datasets = dict(known["datasets"])
    for d in new:
        row = {k: round(v, 6) if isinstance(v, float) else v for k, v in rows[d].items()}
        datasets[d] = row | {"release": release, "methods": roster}
    # one line per dataset, so a new dataset is one added line in a diff
    lines = [f"  {json.dumps(d)}: {json.dumps(datasets[d])}" for d in sorted(datasets)]
    text = '{\n "rule": ' + json.dumps(asdict(rule)) + ',\n "datasets": {\n' + ",\n".join(lines) + "\n }\n}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return new


def _summary(table: pd.DataFrame, counts: Mapping[str, int] | None = None) -> str:
    core = table["core"] if counts is None else table["dataset"].map(counts)
    used = (core * table["hours_per_split"]).sum()
    full = (table["splits"] * table["hours_per_split"]).sum()
    return (
        f"{int(core.sum())} of {int(table['splits'].sum())} splits on {len(table)} datasets, "
        f"{used:,.0f} of {full:,.0f} machine hours ({used / full:.1%})"
    )


def main(argv: list[str] | None = None) -> int:
    """Compute the core counts of the config's core roster from a result store or from saved entries."""
    import argparse
    import importlib

    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="tabarena.contexts.tabarena_v0pt2.arena.config:TabArenaV0pt2Alpha")
    parser.add_argument("--store", help="a result store folder (a packed bucket)")
    parser.add_argument("--arena", default="TabArena-v0.2")
    parser.add_argument("--entries", help="saved entries (parquet), in place of --store")
    parser.add_argument("--cells", help="saved cells (parquet), with --entries")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--write", action="store_true", help="add the counts of new datasets to the counts file")
    parser.add_argument("--recompute", action="store_true", help="with --write, replace every count")
    parser.add_argument("--path", default=str(CORE_COUNTS))
    args = parser.parse_args(argv)

    module, name = args.config.split(":")
    config = getattr(importlib.import_module(module), name)
    rule: CoreRule = config.core
    roster = sorted(config.core_methods())
    if args.entries:
        if not args.cells:
            parser.error("--entries needs --cells")
        entries, cells = pd.read_parquet(args.entries), pd.read_parquet(args.cells)
    elif args.store:
        from tabarena.store.result_store import ResultStore

        context = config.settings().replace(subset="full", roster=config.core_methods()).context()
        store = ResultStore(Path(args.store), args.arena)
        cells = context.cells("full")
        incomplete = [m for m in roster if context.state(store, m, subset="full").state == "incomplete"]
        if incomplete:
            raise SystemExit(f"incomplete on the full set: {incomplete}; the core counts need every split.")
        entries = pd.concat([context.entries(store, m, subset="full", workers=args.workers) for m in roster])
    else:
        parser.error("give --store, or --entries and --cells")
    entries = entries[entries["base_method"].isin(roster) & (entries["variant"] == "default")]
    absent = sorted(set(roster) - set(entries["base_method"]))
    if absent:
        raise SystemExit(f"no entries of the core roster's methods {absent}")
    table = rule.counts(entries, cells)
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(table.sort_values("dataset").to_string(index=False))
    print(f"{rule}: {_summary(table)}")
    if args.write:
        written = write_counts(
            table, rule, methods=roster, release=config.release, path=args.path, recompute=args.recompute
        )
        print(f"wrote the counts of {len(written)} datasets to {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
