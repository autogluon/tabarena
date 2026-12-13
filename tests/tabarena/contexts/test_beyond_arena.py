"""Tests for ``BeyondArenaContext`` (collection-native task metadata)."""

from __future__ import annotations

from tabarena.contexts import BeyondArenaContext


def test_init_resolves_source_name_to_native_collection():
    ctx = BeyondArenaContext()
    assert len(ctx.task_metadata_collection) > 0
    # The committed CSV is self-contained: warehouse + predicate columns inline, no merge step.
    frame = ctx.task_metadata_collection.per_dataset_frame()
    assert {"task_type", "num_text_cols", "num_high_cardinality_cats", "max_train_rows"} <= set(frame.columns)


def test_subset_predicates_cover_beyond_subsets():
    expected = {
        "binary",
        "multiclass",
        "classification",
        "regression",
        "tiny",
        "small",
        "medium",
        "large",
        "random",
        "iid",
        "temporal",
        "grouped",
        "low-dim",
        "high-dim",
        "text",
        "high-cardinality",
        "numerical",
        "lite",
    }
    assert expected <= set(BeyondArenaContext.SUBSET_PREDICATES)


def test_numerical_predicate_excludes_cat_datetime_and_text():
    """``numerical`` keeps only datasets whose feature space is purely numerical."""
    from tabarena.legacy.benchmark.task.metadata import BeyondArenaTaskMetadataCollection

    grid = BeyondArenaTaskMetadataCollection().task_grid()
    mask = BeyondArenaContext.SUBSET_PREDICATES["numerical"].evaluate(grid, name="numerical")
    selected = grid[mask.values]
    assert 0 < len(selected) < len(grid)
    assert not selected["has_categorical"].any()
    assert not selected["has_datetime"].any()
    assert (selected["num_text_cols"] == 0).all()
    # disjoint from the text and high-cardinality slices by construction
    text = BeyondArenaContext.SUBSET_PREDICATES["text"].evaluate(grid, name="text")
    hc = BeyondArenaContext.SUBSET_PREDICATES["high-cardinality"].evaluate(grid, name="high-cardinality")
    assert not (mask & text).any()
    assert not (mask & hc).any()


def test_subset_shortcuts_resolve_on_task_grid():
    """Every shortcut's expression list (including negated atoms like ``"!large"``) evaluates
    against the task grid and selects a non-empty, strictly smaller slice than the full grid.
    """
    from tabarena.legacy.benchmark.task.metadata import BeyondArenaTaskMetadataCollection
    from tabarena.legacy.nips2025_utils.compare import _evaluate_subset_expression

    grid = BeyondArenaTaskMetadataCollection().task_grid()
    predicates = BeyondArenaContext.SUBSET_PREDICATES
    for name, expressions in BeyondArenaContext.SUBSET_SHORTCUTS.items():
        selected = grid
        for expression in expressions:
            mask = _evaluate_subset_expression(expression, selected, predicates=predicates)
            selected = selected[mask.values]
        assert 0 < len(selected) < len(grid), name


def test_subset_shortcut_name_matches_negated_expressions():
    assert BeyondArenaContext.subset_shortcut_name(["core", "high-cardinality", "!large"]) == "hc_nolarge"
    # order-insensitive
    assert BeyondArenaContext.subset_shortcut_name(["!large", "core", "lite", "high-cardinality"]) == "hc_nolarge_lite"
    assert BeyondArenaContext.subset_shortcut_name(["core", "high-cardinality"]) == "high_cardinality"
    assert BeyondArenaContext.subset_shortcut_name(["core", "!large"]) is None
    assert BeyondArenaContext.subset_shortcut_name(["core2k", "high-cardinality", "!large"]) == "core2k_hc_nolarge"
    assert BeyondArenaContext.subset_shortcut_name(["large", "core2k"]) == "core2k_large"


def test_every_core_shortcut_has_a_core2k_twin():
    """Each ``core`` shortcut has a ``core2k_`` twin selecting the same slice on the default protocol."""
    shortcuts = BeyondArenaContext.SUBSET_SHORTCUTS
    core = {name: expressions for name, expressions in shortcuts.items() if "core" in expressions}
    assert core
    for name, expressions in core.items():
        assert shortcuts[f"core2k_{name}"] == ["core2k" if e == "core" else e for e in expressions]
    assert len(shortcuts) == 2 * len(core)


def test_size_buckets_partition_datasets_by_largest_training_split():
    """The size buckets are defined on each dataset's largest training split.

    Temporal datasets have training splits of different sizes. Bucketing on the largest one gives the
    counts the BeyondArena paper reports (52 tiny, 38 small, 30 medium, 22 large); bucketing on the
    mean split size would move ``garments_worker_productivity`` to tiny and ``sf_permit_time`` to
    medium (autogluon/tabarena#523).
    """
    from tabarena.legacy.benchmark.task.metadata import BeyondArenaTaskMetadataCollection

    collection = BeyondArenaTaskMetadataCollection()
    predicates = BeyondArenaContext.SUBSET_PREDICATES
    buckets = {
        name: set(collection.subset_tasks(subset=[name], predicates=predicates).per_dataset_frame()["dataset"])
        for name in ("tiny", "small", "medium", "large")
    }
    assert {name: len(datasets) for name, datasets in buckets.items()} == {
        "tiny": 52,
        "small": 38,
        "medium": 30,
        "large": 22,
    }
    all_datasets = set(collection.per_dataset_frame()["dataset"])
    assert set().union(*buckets.values()) == all_datasets
    assert sum(len(datasets) for datasets in buckets.values()) == len(all_datasets)
    assert "garments_worker_productivity-7b6a94e87c93" in buckets["small"]
    assert "sf_permit_time-a3faf4c318ef" in buckets["large"]
