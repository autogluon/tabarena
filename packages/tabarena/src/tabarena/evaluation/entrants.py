"""Who competes in a leaderboard, and why that has to be a recompute.

Every headline TabArena number is *pool-relative*. Elo is pairwise over the participants,
improvability is ``1 - best_error_in_pool / error``, and rank / harmonic rank are positions
within the field. Change who competes and everyone's numbers change, so "hide the systems"
cannot be a client-side filter over one published table: it has to be its own evaluation,
exactly like ``imputation_yes`` / ``imputation_no``.

Two axes decide who competes. A method is a model or a system (``method_class``), and it runs
locally or behind a closed-source API (the ``closed-source-api`` tag). Local models always compete.
:data:`ENTRANT_CATEGORIES` holds the independently selectable groups: two for systems (``open`` for
the systems without an LLM, ``llm`` for those with one) and one for the API axis (``api``), which
applies to models and systems alike. Every combination is published as its own :class:`EntrantPool`
under ``entrants_<key>/``. Independent rather than cumulative on purpose: "API models but no
systems" and "LLM-based systems but not the plain ones" are questions people actually have, and a
ladder cannot express them.

Every pool also has a twin without the methods that carry a leakage warning
(:attr:`~tabarena.models._method_metadata.MethodMetadata.leakage_evidence`), under
``entrants_<key>_noleak/``, for the same reason: leaving a method out changes everyone's numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

from tabarena.models._method_metadata import MethodTag

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pandas as pd

    from tabarena.models._method_metadata import MethodMetadata


@dataclass(frozen=True)
class EntrantCategory:
    """One independently selectable group of entrants.

    Attributes:
    ----------
    key
        Short id used in the pool's folder segment and by the leaderboard's toggles.
    label
        What the toggle shows.
    tag
        The :class:`~tabarena.models._method_metadata.MethodTag` this category covers, or
        ``None`` for the systems without an LLM. A method needs every tag it carries selected;
        a system without ``with-llm`` additionally needs ``None``'s category.
    note
        One line explaining what selecting it adds.
    """

    key: str
    label: str
    tag: str | None
    note: str


#: The selectable groups, in toggle order. ``open`` and ``llm`` select systems; ``api`` selects the
#: closed-source API implementations of models and systems alike. A method needs every category it
#: belongs to selected, so an API model appears only when `api` is on, and an API system without
#: an LLM only when both `open` and `api` are on. The key ``open`` predates the API axis and stays
#: for the published folder layout; it means "systems without an LLM", local or API.
ENTRANT_CATEGORIES: list[EntrantCategory] = [
    EntrantCategory(
        key="open",
        label="📊 Systems",
        tag=None,
        note="Systems without an LLM, such as AutoGluon.",
    ),
    EntrantCategory(
        key="llm",
        label="🤖 Systems with LLMs",
        tag=MethodTag.WITH_LLM,
        note="Systems with an LLM in the loop, including agents.",
    ),
    EntrantCategory(
        key="api",
        label="🔒 Closed-source APIs",
        tag=MethodTag.CLOSED_SOURCE_API,
        note="Models and systems that run behind a remote API whose internals we cannot inspect.",
    ),
]

ENTRANT_CATEGORIES_BY_KEY: dict[str, EntrantCategory] = {c.key: c for c in ENTRANT_CATEGORIES}

#: Folder segment for the pool where only local models compete.
MODELS_ONLY_KEY = "models"
#: Ends the key of a pool's twin without the methods that carry a leakage warning.
NO_LEAKAGE_SUFFIX = "_noleak"


def pool_key(categories: Iterable[str], *, exclude_leakage: bool = False) -> str:
    """Folder segment for a set of selected categories, in :data:`ENTRANT_CATEGORIES` order.

    ``exclude_leakage`` names the pool's twin without the methods that carry a leakage warning.
    """
    selected = set(categories)
    ordered = [c.key for c in ENTRANT_CATEGORIES if c.key in selected]
    key = "_".join(ordered) if ordered else MODELS_ONLY_KEY
    return key + NO_LEAKAGE_SUFFIX if exclude_leakage else key


def has_leakage_warning(leakage_evidence) -> bool:
    """Whether a ``leakage_evidence`` value marks a method as carrying a leakage warning.

    The value comes from a metadata object or an info-frame cell, where a missing one reads as NaN.
    """
    return isinstance(leakage_evidence, str) and bool(leakage_evidence)


@dataclass(frozen=True)
class EntrantPool:
    """One field of competitors, evaluated together.

    Attributes:
    ----------
    key
        Folder segment for this pool's artifacts (``entrants_<key>/``).
    categories
        The selected :data:`ENTRANT_CATEGORIES` keys. Empty means local models only.
    exclude_leakage
        Whether the methods with a leakage warning stay out of this pool.
    """

    key: str
    categories: frozenset[str]
    exclude_leakage: bool = False

    @property
    def label(self) -> str:
        """What the leaderboard calls this pool."""
        if not self.categories:
            label = "Models only"
        else:
            label = "Models + " + ", ".join(c.label for c in ENTRANT_CATEGORIES if c.key in self.categories)
        return label + ", without leakage warnings" if self.exclude_leakage else label

    @property
    def allowed_tags(self) -> frozenset[str]:
        """Tags a competing system may carry, from the selected categories."""
        return frozenset(c.tag for c in ENTRANT_CATEGORIES if c.key in self.categories and c.tag is not None)

    @property
    def includes_systems_without_llm(self) -> bool:
        """Whether the systems without an LLM compete (local or API, as the ``api`` category says)."""
        return any(c.key in self.categories and c.tag is None for c in ENTRANT_CATEGORIES)

    def admits(self, method_class: str, tags: Iterable[str], *, leakage: bool = False) -> bool:
        """Whether a method with this class and these tags competes in this pool.

        Every tag a method carries has to be selected, whatever its class, so a method is never
        admitted on the strength of a property the reader excluded: an API model needs ``api``.
        A system additionally needs a system category: ``llm`` covers it when it carries
        ``with-llm``, and ``open`` has to be selected otherwise. A local, untagged model always
        competes. A method with a leakage warning (``leakage``) stays out of a pool that excludes
        them, whatever its class.
        """
        if leakage and self.exclude_leakage:
            return False
        tags = set(tags)
        if not tags <= self.allowed_tags:
            return False
        if method_class != "system":
            return True
        return MethodTag.WITH_LLM in tags or self.includes_systems_without_llm

    def admits_metadata(self, method_metadata: MethodMetadata) -> bool:
        """:meth:`admits` for a :class:`MethodMetadata` (or a stand-in without the leakage fields)."""
        return self.admits(
            method_metadata.method_class,
            method_metadata.tags,
            leakage=has_leakage_warning(getattr(method_metadata, "leakage_evidence", None)),
        )


def _all_pools() -> list[EntrantPool]:
    """Every combination of the categories, smallest field first.

    Then each one's twin without the methods that carry a leakage warning.
    """
    keys = [c.key for c in ENTRANT_CATEGORIES]
    pools = []
    for exclude_leakage in (False, True):
        for size in range(len(keys) + 1):
            for combo in combinations(keys, size):
                pools.append(
                    EntrantPool(
                        key=pool_key(combo, exclude_leakage=exclude_leakage),
                        categories=frozenset(combo),
                        exclude_leakage=exclude_leakage,
                    )
                )
    return pools


#: Every published pool. ``2 * 2 ** len(ENTRANT_CATEGORIES)`` of them (each combination, with and
#: without the methods that carry a leakage warning), so adding a category doubles the artifact
#: count and the generation time; that is the price of independent toggles.
ENTRANT_POOLS: list[EntrantPool] = _all_pools()

#: Pool key -> pool, for lookups by folder segment.
ENTRANT_POOLS_BY_KEY: dict[str, EntrantPool] = {pool.key: pool for pool in ENTRANT_POOLS}

#: The pool the website opens on: local models only, with no system and no API in the field.
DEFAULT_ENTRANT_POOL = ENTRANT_POOLS_BY_KEY[MODELS_ONLY_KEY]


def get_entrant_pool(key: str) -> EntrantPool:
    """Look a pool up by its folder-segment key."""
    try:
        return ENTRANT_POOLS_BY_KEY[key]
    except KeyError:
        raise ValueError(f"Unknown entrant pool {key!r}. Valid keys: {list(ENTRANT_POOLS_BY_KEY)}") from None


def filter_results_to_pool(
    df_results: pd.DataFrame,
    pool: EntrantPool,
    method_metadata_info: pd.DataFrame,
) -> pd.DataFrame:
    """Drop the rows of ``df_results`` whose method does not compete in ``pool``.

    ``method_metadata_info`` is a :meth:`MethodMetadataCollection.info` frame carrying
    ``method_class``, ``tags`` and ``leakage_evidence``, joined on ``(ta_name, ta_suite)`` the same way
    ``website_format.format_leaderboard`` joins it. A results row whose method is missing from
    the info frame is kept: an unknown method defaults to being a model, which is what every
    pre-existing result is.
    """
    info = method_metadata_info.rename(columns={"method": "ta_name", "suite": "ta_suite"})
    admitted = _admitted_methods(pool, info)
    known = set(zip(info["ta_name"], info["ta_suite"], strict=True))
    keys = list(zip(df_results["ta_name"], df_results["ta_suite"], strict=True))
    keep = [key in admitted or key not in known for key in keys]
    return df_results.loc[keep]


def _admitted_methods(pool: EntrantPool, info: pd.DataFrame) -> frozenset[tuple[str, str]]:
    """The ``(ta_name, ta_suite)`` keys of the rows of ``info`` that compete in ``pool``."""
    return frozenset(
        (row.ta_name, row.ta_suite)
        for row in info.itertuples()
        if pool.admits(
            getattr(row, "method_class", "model"),
            getattr(row, "tags", ()) or (),
            leakage=has_leakage_warning(getattr(row, "leakage_evidence", None)),
        )
    )


def group_identical_pools(method_metadata_info: pd.DataFrame) -> list[list[str]]:
    """The keys of :data:`ENTRANT_POOLS`, grouped by the set of methods each pool admits.

    Pools that admit the same methods publish the same numbers: a category nobody has entered yet
    (no method carries its tag) adds no one, so every pool selecting it is a copy of the pool
    without it. The website build computes each group once and publishes it under every key.
    Groups and the keys inside them keep the order of :data:`ENTRANT_POOLS`.
    """
    info = method_metadata_info.rename(columns={"method": "ta_name", "suite": "ta_suite"})
    groups: dict[frozenset, list[str]] = {}
    for pool in ENTRANT_POOLS:
        groups.setdefault(_admitted_methods(pool, info), []).append(pool.key)
    return list(groups.values())
