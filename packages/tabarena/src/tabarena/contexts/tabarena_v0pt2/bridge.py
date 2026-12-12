"""The bridge panel: the same methods on the datasets a legacy arena and TabArena-v0.2 share.

Legacy results never enter a v0.2 aggregate. The splits, the inner validation, the budgets and for some datasets
the metric differ, so an error of one arena says nothing next to an error of the other. What the two arenas can be
held against each other on is the order of the methods. :func:`bridge_panel` ranks a few reference methods on
every shared dataset once by their legacy errors and once by their v0.2 errors, and :func:`bridge_agreement`
states how far the two orders agree. Both take result tables (``dataset``, ``method``, ``metric_error``, one row
per split), so this module imports nothing of the legacy code: the caller loads the legacy table from its arena
context and hands it in.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

SHARED_COLUMNS = ("dataset", "legacy_dataset")
"""The columns of :func:`shared_datasets`."""
PANEL_COLUMNS = (
    "dataset",
    "legacy_dataset",
    "method",
    "legacy_method",
    "n_splits",
    "legacy_n_splits",
    "error",
    "legacy_error",
    "rank",
    "legacy_rank",
)
"""The columns of :func:`bridge_panel`."""
AGREEMENT_COLUMNS = ("dataset", "n_methods", "n_pairs", "n_same_order", "same_order", "spearman")
"""The columns of :func:`bridge_agreement`."""
ALL_SHARED = "all shared datasets"
"""The ``dataset`` of the last row of :func:`bridge_agreement`, which sums up the rows above it."""


BUILD_ID = re.compile(r"-[0-9a-f]{12}$")
"""The end of a dataset name in the results of BeyondArena: the build of its container (``credit_g-6ced9fa4ef3f``)."""


def _key(name: str) -> str:
    """A dataset name without case and punctuation: ``credit_g`` and ``credit-g`` are one key."""
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _legacy_key(name: str) -> str:
    """The key of a legacy name, which may end with the build of its container."""
    return _key(BUILD_ID.sub("", str(name)))


def _by_key(names: Iterable[str], side: str, key: Callable[[str], str] = _key) -> dict[str, str]:
    """The names of one arena by their key; two names with one key are refused."""
    out: dict[str, str] = {}
    for name in sorted(set(names)):
        if out.setdefault(key(name), name) != name:
            raise ValueError(
                f"The {side} datasets {out[key(name)]!r} and {name!r} differ in case or punctuation only, so a "
                "match by name cannot tell them apart. Name the pairs of both in `aliases`."
            )
    return out


def shared_datasets(
    datasets: Iterable[str], legacy_datasets: Iterable[str], *, aliases: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """The datasets of a v0.2 release that a legacy arena also holds, with their name on both sides.

    Args:
        datasets: The dataset names of the v0.2 side.
        legacy_datasets: The dataset names of the legacy arena.
        aliases: The legacy name of a v0.2 dataset whose names differ by more than case and punctuation, as
            ``{v0.2 name: legacy name}``. An alias goes before a match by name.

    Returns:
        ``dataset`` (the v0.2 name) and ``legacy_dataset``, one row per shared dataset, sorted by ``dataset``.
        Two datasets are the same when an alias says so, or when their names are equal apart from case and
        punctuation (``credit_g`` and ``credit-g``). A legacy name may end with the build of its container
        (:data:`BUILD_ID`), as the names in the results of BeyondArena do.

    Raises:
        ValueError: An alias names a dataset its side does not hold, or two v0.2 datasets end at one legacy
            dataset.
    """
    datasets, legacy_datasets = set(datasets), set(legacy_datasets)
    aliases = dict(aliases or {})
    unknown = sorted(set(aliases) - datasets) + sorted(set(aliases.values()) - legacy_datasets)
    if unknown:
        raise ValueError(f"`aliases` names datasets that the results of their side do not hold: {unknown}.")
    legacy_by_key = _by_key(legacy_datasets - set(aliases.values()), "legacy", _legacy_key)
    pairs = dict(aliases)
    for key, name in _by_key(datasets - set(aliases), "v0.2").items():
        if key in legacy_by_key:
            pairs[name] = legacy_by_key[key]
    ends = pd.Series(pairs, dtype=object)
    twice = sorted(ends.index[ends.duplicated(keep=False)])
    if twice:
        raise ValueError(f"The v0.2 datasets {twice} end at the same legacy dataset; a shared dataset has one name.")
    return pd.DataFrame(sorted(pairs.items()), columns=list(SHARED_COLUMNS))


def _mean_errors(results: pd.DataFrame, datasets: Mapping[str, str], methods: Mapping[str, str]) -> pd.DataFrame:
    """The mean error and the split count of every wanted method on every wanted dataset, under the mapped names."""
    kept = results[results.dataset.isin(datasets) & results.method.isin(methods)]
    kept = kept.assign(metric_error=kept.metric_error.astype(float)).dropna(subset=["metric_error"])
    kept = kept.assign(dataset=kept.dataset.map(datasets), method=kept.method.map(methods))
    return kept.groupby(["dataset", "method"]).metric_error.agg(error="mean", n_splits="size")


def bridge_panel(
    results: pd.DataFrame,
    legacy_results: pd.DataFrame,
    *,
    methods: Mapping[str, str] | Sequence[str] | None = None,
    aliases: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Per shared dataset and panel method: its error and its rank among the panel under both arenas.

    Args:
        results: The v0.2 results, one row per split with ``dataset``, ``method`` and ``metric_error``
            (:attr:`Evaluation.results <tabarena.contexts.tabarena_v0pt2.Evaluation>`).
        legacy_results: The results of the legacy arena in the same three columns, as its context loads them.
        methods: The panel. ``{v0.2 method: legacy method}`` when the two arenas name an entry differently, a
            list of names both use, or ``None`` for every method name the two tables share.
        aliases: Datasets whose names differ between the arenas (:func:`shared_datasets`).

    Returns:
        :data:`PANEL_COLUMNS`. ``error`` and ``legacy_error`` are means over the splits of each arena that hold
        a value; they are on different splits and can be on different metrics, so read them per column and never
        against each other. ``rank`` and ``legacy_rank`` order the panel methods on that dataset within one
        arena, 1 for the lowest error and the mean rank for equal errors. A method is on a dataset when both
        arenas hold a value for it there, so both ranks of a dataset are over the same methods.
    """
    shared = shared_datasets(results.dataset.unique(), legacy_results.dataset.unique(), aliases=aliases)
    if methods is None:
        methods = sorted(set(results.method) & set(legacy_results.method))
    names = dict(methods) if isinstance(methods, Mapping) else {name: name for name in methods}
    new = _mean_errors(results, dict(zip(shared.dataset, shared.dataset, strict=True)), {name: name for name in names})
    old = _mean_errors(
        legacy_results,
        dict(zip(shared.legacy_dataset, shared.dataset, strict=True)),
        {legacy: name for name, legacy in names.items()},
    )
    both = new.join(old.add_prefix("legacy_"), how="inner").reset_index()
    both["rank"] = both.groupby("dataset").error.rank(method="average")
    both["legacy_rank"] = both.groupby("dataset").legacy_error.rank(method="average")
    both["legacy_dataset"] = both.dataset.map(dict(zip(shared.dataset, shared.legacy_dataset, strict=True)))
    both["legacy_method"] = both.method.map(names)
    return both.sort_values(["dataset", "method"], ignore_index=True)[list(PANEL_COLUMNS)]


def _agreement(of_dataset: pd.DataFrame) -> dict[str, float]:
    """How far the two orders of the methods of one dataset agree."""
    pairs = same = 0
    for (rank_a, legacy_a), (rank_b, legacy_b) in combinations(
        zip(of_dataset["rank"], of_dataset.legacy_rank, strict=False), 2
    ):
        if rank_a != rank_b and legacy_a != legacy_b:  # a tie in either arena orders nothing
            pairs += 1
            same += (rank_a < rank_b) == (legacy_a < legacy_b)
    ordered = of_dataset["rank"].std() > 0 and of_dataset.legacy_rank.std() > 0  # one method has no spread
    spearman = of_dataset["rank"].corr(of_dataset.legacy_rank) if ordered else np.nan
    return {"n_methods": len(of_dataset), "n_pairs": pairs, "n_same_order": same, "spearman": spearman}


def bridge_agreement(panel: pd.DataFrame) -> pd.DataFrame:
    """Per shared dataset, and over all of them: how far the two arenas order the panel methods alike.

    Args:
        panel: :func:`bridge_panel`.

    Returns:
        :data:`AGREEMENT_COLUMNS`, one row per dataset and a last row :data:`ALL_SHARED`. ``n_pairs`` counts
        the pairs of methods that both arenas order (no tie in either), ``n_same_order`` those that both order
        the same way, and ``same_order`` is their share. ``spearman`` is the rank correlation of the two orders
        of a dataset, empty when an arena holds one rank for all methods. The last row sums the pairs over the
        datasets, counts the methods on any dataset and gives the mean ``spearman`` of the datasets that have
        one.
    """
    rows = [{"dataset": dataset, **_agreement(of_dataset)} for dataset, of_dataset in panel.groupby("dataset")]
    out = pd.DataFrame(rows, columns=[name for name in AGREEMENT_COLUMNS if name != "same_order"])
    total = {
        "dataset": ALL_SHARED,
        "n_methods": panel.method.nunique(),
        "n_pairs": out.n_pairs.sum(),
        "n_same_order": out.n_same_order.sum(),
        "spearman": out.spearman.mean(),
    }
    out = pd.concat([out, pd.DataFrame([total])], ignore_index=True)
    out[["n_methods", "n_pairs", "n_same_order"]] = out[["n_methods", "n_pairs", "n_same_order"]].astype(int)
    out["same_order"] = (out.n_same_order / out.n_pairs).where(out.n_pairs > 0)
    return out[list(AGREEMENT_COLUMNS)]
