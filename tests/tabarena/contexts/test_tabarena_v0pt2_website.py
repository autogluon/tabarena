"""The website tables of a v0.2 leaderboard: the columns the leaderboard Space reads and the folders it filters by."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2 import EvaluationSettings, SplitSet
from tabarena.contexts.tabarena_v0pt2.tuning import TRAJECTORY_KS, trajectory_ks
from tabarena.contexts.tabarena_v0pt2.website.leaderboard import (
    GRID_AXES,
    LEADERBOARD_FILE,
    N_DATASETS_FILE,
    cell_path,
    grid_cells,
    method_facts,
    pool_entries,
    view_entries,
    website_leaderboard,
    website_rows,
    write_website_grid,
    write_website_leaderboard,
)
from tabarena.contexts.tabarena_v0pt2.website.pages import (
    OVERVIEW_FOLDER,
    PAGES,
    PARETO_PAGE,
    PER_DATASET_PAGE,
    TABLE_PAGE,
    TRAJECTORY_PAGE,
    WINRATE_PAGE,
    overview_frame,
    overview_label,
    pareto_axes,
    pareto_points,
    per_dataset_page,
    per_dataset_trajectories,
    trajectory_entries,
    trajectory_page,
    trajectory_points,
    website_pages,
    winrate_matrix,
)
from tabarena.method import MethodEntry, register_method
from tabarena.store import ResultStore, layout, write_references
from tabarena.website.page_pack import PAGES_FILE, read_page_pack
from tabarena.website.website_format import Constants, format_leaderboard
from tests.tabarena.run.helpers import ToySystem
from tests.tabarena.store.conftest import host
from tests.tabarena.store.helpers import ARENA, RELEASE, ToyTuned, register_toys, release, run

DATASETS = ("toy_binary", "toy_reg")
TWO_SPLITS = SplitSet("two", tasks=lambda spec: spec.name in DATASETS, splits=lambda spec: [(0, 0), (0, 1)])
REFERENCE = "ToySystem (default)"


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    """Two configs of two methods on two splits of two tasks, evaluated."""
    tmp = tmp_path_factory.mktemp("website")
    with pytest.MonkeyPatch.context() as monkeypatch:
        register_toys()
        release(tmp, monkeypatch)
        for method in ("ToySystem", "ToyTuned"):
            for dataset in DATASETS:
                for fold in (0, 1):
                    for config in (0, 1):
                        run(tmp, method, dataset, config=config, fold=fold)
            host(tmp, method, name=method)
        write_references(RELEASE, tmp / "bucket", datasets=list(DATASETS))
        store = ResultStore(tmp / "bucket", ARENA)
        context = TabArenaV0pt2Context(RELEASE, n_configs=2)
        settings = EvaluationSettings(reference=(REFERENCE,))
        evaluated = context.evaluate(store, ["ToySystem", "ToyTuned"], splits=TWO_SPLITS, settings=settings)
        # Both toys are systems to a run; the leaderboard of this test holds one of them as a model.
        kind = evaluated.entries.base_method.map({"ToySystem": "system", "ToyTuned": "model"})
        yield store, dataclasses.replace(evaluated, entries=evaluated.entries.assign(kind=kind))


@pytest.fixture(scope="module")
def trajectories(evaluation):
    """The tuning trajectories of the methods of ``evaluation``: their entries over the config counts."""
    store, evaluated = evaluation
    context = TabArenaV0pt2Context(RELEASE, n_configs=2)
    found = context.evaluate(
        store, ["ToySystem", "ToyTuned"], splits=TWO_SPLITS, settings=evaluated.settings, ks=TRAJECTORY_KS
    )
    kind = found.entries.base_method.map({"ToySystem": "system", "ToyTuned": "model"})
    return dataclasses.replace(found, entries=found.entries.assign(kind=kind))


@pytest.fixture(scope="module")
def four_configs(tmp_path_factory):
    """Four configs of ``ToyTuned`` next to two of ``ToySystem``: the leaderboard and the trajectories over 2, 3, 4."""
    tmp = tmp_path_factory.mktemp("trajectories")
    columns = (["a"], ["b"], ["a", "b", "c"], ["c"])
    with pytest.MonkeyPatch.context() as monkeypatch:
        register_toys()
        configs = tuple({"columns": names} for names in columns)
        register_method(MethodEntry(name="ToyTuned", cls=ToyTuned, configs=configs), replace=True)
        register_method(MethodEntry(name="ToySystem", cls=ToySystem, configs=({}, {"folds": 3})), replace=True)
        release(tmp, monkeypatch)
        for method, count in (("ToySystem", 2), ("ToyTuned", 4)):
            for dataset in DATASETS:
                for fold in (0, 1):
                    for config in range(count):
                        run(tmp, method, dataset, config=config, fold=fold)
            host(tmp, method, name=method)
        write_references(RELEASE, tmp / "bucket", datasets=list(DATASETS))
        store = ResultStore(tmp / "bucket", ARENA)
        context = TabArenaV0pt2Context(RELEASE, n_configs=4)
        chosen = {"splits": TWO_SPLITS, "settings": EvaluationSettings(reference=(REFERENCE,))}
        leaderboard = context.evaluate(store, ["ToySystem", "ToyTuned"], **chosen)
        yield context, store, leaderboard, context.evaluate(store, ["ToySystem", "ToyTuned"], ks=(2, 3), **chosen)
        register_toys()


def test_the_facts_of_a_method_come_from_its_registry_entry():
    facts = method_facts(["LightGBM", "AutoGluon", "NoSuchMethod", "LightGBM"])

    assert list(facts.index) == ["LightGBM", "AutoGluon", "NoSuchMethod"]
    lightgbm, autogluon, unknown = (facts.loc[name] for name in facts.index)
    assert (lightgbm.display_name, lightgbm.family, lightgbm.Hardware) == ("LightGBM", "GBM", "CPU")
    assert (lightgbm.MethodClass, lightgbm.Organization, lightgbm.License) == ("model", "Microsoft", "MIT")
    assert (autogluon.MethodClass, autogluon.Hardware, autogluon.Organization) == ("system", "GPU", "Amazon")
    assert autogluon.display_name.startswith("AutoGluon")
    assert (unknown.display_name, unknown.Hardware, unknown.Tags) == ("NoSuchMethod", "Missing", "")


def test_a_leaderboard_is_written_in_the_columns_the_space_reads(evaluation, tmp_path):
    store, evaluated = evaluation
    leaderboard = evaluated.leaderboard()
    assert leaderboard.imputed.eq(0).all(), "nothing failed, so no cell of a row is imputed"
    checked = {name: store.data_checked(name) for name in ("ToySystem", "ToyTuned")}
    assert checked == {"ToySystem": False, "ToyTuned": False}

    table = website_leaderboard(evaluated, data_checked={"ToySystem": True, "ToyTuned": False})

    legacy = pd.DataFrame(
        {
            "method": ["a"],
            "elo": [1000.0],
            "elo+": [1.0],
            "elo-": [1.0],
            "normalized-error": [0.0],
            "mrr": [1.0],
            "rank": [1.0],
            "improvability": [0.0],
            "median_time_train_s_per_1K": [1.0],
            "median_time_infer_s_per_1K": [1.0],
        }
    )
    assert list(table.columns) == list(format_leaderboard(legacy, include_type=True).columns)
    assert table.attrs["n_datasets"] == 2
    assert set(table.Model) == set(leaderboard.index), "a toy is in no registry and keeps its name"
    assert table["Elo [⬆️]"].is_monotonic_decreasing
    rows = table.set_index("Model")
    assert rows.loc[REFERENCE, "Elo [⬆️]"] == 1000
    assert rows.loc[REFERENCE, ["MethodClass", "TypeName", "Verified"]].tolist() == ["system", Constants.system, "✔️"]
    tuned = rows[rows.index.str.startswith("ToyTuned")]
    assert "ToyTuned (default)" in tuned.index and len(tuned) == (leaderboard.kind == "model").sum()
    assert set(tuned.MethodClass) == {"model"} and set(tuned.Verified) == {"➖"}
    assert set(tuned.TypeName) == {Constants.other}, "the type of a model is read from its name"
    assert set(tuned.Hardware) == {"Missing"}
    per_1k = leaderboard["median_time_to_deploy_s_per_1k"].round(2)
    assert rows["Median Train Time (s/1K) [⬇️]"].to_dict() == pytest.approx(per_1k.to_dict())
    assert rows["Score [⬆️]"].to_dict() == pytest.approx((1 - leaderboard["normalized-error"]).round(3).to_dict())
    assert set(website_leaderboard(evaluated).Verified) == {"Unknown"}

    pointer = Path(store.root) / layout.current_key(ARENA, "ToySystem")
    held = json.loads(pointer.read_text())
    pointer.write_text(json.dumps(held | {"data_checked": True}))
    context = TabArenaV0pt2Context(RELEASE, n_configs=2)
    every_entry = context.website_leaderboard(store, evaluated, tuning=None)
    assert every_entry.set_index("Model").Verified.to_dict() == rows.Verified.to_dict()
    held.pop("data_checked")
    pointer.write_text(json.dumps(held | {"verified": True}))
    assert store.data_checked("ToySystem"), "a pointer that states the check under the field's first name"

    assert view_entries(evaluated, "configs") == [name for name in evaluated.entries.method if "@T" not in name]
    one_view = context.website_leaderboard(store, evaluated)
    assert sorted(one_view.Model) == sorted(
        f"{method} ({variant})"
        for method in ("ToySystem", "ToyTuned")
        for variant in ("default", "tuned", "tuned + ensembled")
    ), "the tuning view over the configs of a method, named as the Space names the variants"
    in_time = website_leaderboard(evaluated, tuning="time").set_index("Model")
    leaderboard_of_time = evaluated.leaderboard(entries=view_entries(evaluated, "time"))
    assert in_time.loc["ToyTuned (tuned)", "Elo [⬆️]"] == round(leaderboard_of_time.loc["ToyTuned (tuned@T)", "elo"])
    with pytest.raises(ValueError, match="tuning views of a website are configs, time"):
        website_leaderboard(evaluated, tuning="2")
    untimed = evaluated.entries[~evaluated.entries.method.str.startswith("ToySystem (tuned@T")]
    one_entry = dataclasses.replace(evaluated, entries=untimed)
    assert [name for name in view_entries(one_entry, "time") if "tuned" in name] == [
        "ToySystem (tuned@2)",
        "ToySystem (tuned@2 + ensemble)",
        "ToyTuned (tuned@T)",
        "ToyTuned (tuned@T + ensemble)",
    ], "a method without an entry under the time budget is there with the entries of its config count"

    facts = method_facts(["ToySystem", "ToyTuned"])
    facts.loc["ToyTuned", ["display_name", "Organization"]] = ["Toy Tuned", "Toys"]
    named = website_leaderboard(evaluated, facts=facts, kinds=["model"])
    assert set(named.Model) == {name.replace("ToyTuned", "Toy Tuned") for name in tuned.index}
    assert set(named.Organization) == {"Toys"}
    with pytest.raises(ValueError, match="Elo"):
        website_leaderboard(evaluated, include_elo=False)

    path = write_website_leaderboard(table, tmp_path / "cell")
    assert path == tmp_path / "cell" / LEADERBOARD_FILE
    assert list(pd.read_csv(path).columns) == list(table.columns)


def test_the_cells_of_the_grid_are_read_from_the_catalog():
    catalog = pd.DataFrame(
        {
            "name": ["wide_text", "small_time", "big_groups", "tiny_iid"],
            "split_kind": ["iid", "temporal", "grouped", "iid"],
            "n_train_max": [20_000, 5_000, 400_000, 1_000],
            "n_features": [101, 12, 100, 3],
            "feature_kinds": ["numeric: 100, text: 1", "datetime: 1, numeric: 11", "numeric: 100", "categorical: 3"],
            "problem_type": ["binary", "regression", "multiclass", "binary"],
            "n_high_cardinality": pd.array([2, 0, pd.NA, 0], dtype="Int64"),
        }
    )

    cells = grid_cells(catalog)
    earlier = grid_cells(catalog.drop(columns="n_high_cardinality"))
    assert not earlier.get(("all", "all", "high-cardinality", "all")), "a build without category counts has none"
    assert earlier[("all", "all", "all", "all")] == cells[("all", "all", "all", "all")]

    everything = ("all", "all", "all", "all")
    assert next(iter(cells)) == everything and cells[everything] == sorted(catalog.name)
    assert all(len(cell) == len(GRID_AXES) for cell in cells)
    assert cells["random", "all", "all", "all"] == ["tiny_iid", "wide_text"]
    assert cells["all", "tiny", "all", "all"] == ["tiny_iid"], "1,000 rows are tiny, 1,001 are small"
    assert cells["all", "large", "low-dim", "multiclass"] == ["big_groups"], "100 features are low-dimensional"
    assert cells["all", "all", "high-dim", "all"] == cells["all", "all", "text", "all"] == ["wide_text"]
    assert cells["all", "all", "high-cardinality", "all"] == ["wide_text"], (
        "a build without the counts is in no such cell"
    )
    assert cells["all", "all", "all", "classification"] == ["big_groups", "tiny_iid", "wide_text"]
    assert cells["temporal", "small", "low-dim", "regression"] == ["small_time"]
    assert ("temporal", "all", "all", "binary") not in cells, "a cell without a dataset is left out"
    assert cell_path(("temporal", "small", "low-dim", "regression")) == Path(
        "split_temporal/size_small/features_low-dim/tasks_regression"
    )


def test_an_entry_competes_in_the_pools_its_kind_and_the_tags_of_its_method_allow(evaluation):
    _, evaluated = evaluation
    entries = evaluated.entries
    models = set(entries[entries.kind == "model"].method)

    pools = pool_entries(evaluated)

    assert set(pools["models"]) == models and set(pools["models_noleak"]) == models
    assert set(pools["open"]) == set(entries.method), "the pool with the systems that have no LLM"
    assert set(pools["llm"]) == models and set(pools["api"]) == models

    facts = method_facts(["ToySystem", "ToyTuned"])
    facts.loc["ToyTuned", ["Tags", "Leakage"]] = ["closed-source-api", "its prior was trained on one dataset"]
    behind_an_api = pool_entries(evaluated, facts)
    assert behind_an_api["models"] == [] and set(behind_an_api["api"]) == models
    assert set(behind_an_api["open_api"]) == set(entries.method)
    assert set(behind_an_api["open_api_noleak"]) == set(entries.method) - models


def test_the_grid_is_one_table_per_pool_and_cell_with_the_datasets_of_each(evaluation, tmp_path):
    store, evaluated = evaluation
    context = TabArenaV0pt2Context(RELEASE, n_configs=2)
    catalog = context.catalog()
    assert {"toy_binary", "toy_multi", "toy_reg"} <= set(catalog.name), "toy_multi is in the release and not evaluated"

    counts = context.write_website_grid(store, evaluated, tmp_path / "site")

    everything = cell_path(("all", "all", "all", "all"))
    regression = cell_path(("all", "all", "all", "regression"))
    assert counts[Path("entrants_open") / everything] == 2 and counts[Path("entrants_open") / regression] == 1
    assert not any("tasks_multiclass" in str(path) for path in counts), "no evaluated dataset is multiclass"
    assert json.loads((tmp_path / "site" / N_DATASETS_FILE).read_text()) == {
        path.as_posix(): n for path, n in counts.items()
    }
    for path in counts:
        assert (tmp_path / "site" / path / LEADERBOARD_FILE).is_file()

    whole = pd.read_csv(tmp_path / "site" / "entrants_open" / everything / LEADERBOARD_FILE)
    table = context.website_leaderboard(store, evaluated)
    assert whole.Model.tolist() == table.Model.tolist()
    assert whole["Elo [⬆️]"].tolist() == table["Elo [⬆️]"].tolist()
    one = pd.read_csv(tmp_path / "site" / "entrants_open" / regression / LEADERBOARD_FILE)
    on_regression = website_leaderboard(evaluated.on(["toy_reg"]), tuning="configs")
    assert one.set_index("Model")["Elo [⬆️]"].to_dict() == on_regression.set_index("Model")["Elo [⬆️]"].to_dict()
    models = pd.read_csv(tmp_path / "site" / "entrants_models" / everything / LEADERBOARD_FILE)
    assert set(models.MethodClass) == {"model"}
    assert sorted(models.Model) == ["ToyTuned (default)", "ToyTuned (tuned + ensembled)", "ToyTuned (tuned)"]

    version, pages = read_page_pack(tmp_path / "site" / PAGES_FILE)
    browsers = {f"{path.as_posix()}/{PER_DATASET_PAGE}" for path in counts if path.parts[1:] == everything.parts}
    assert len(browsers) == len({path.parts[0] for path in counts}), "one per pool, of its unfiltered cell"
    assert version and set(pages) - browsers == {f"{path.as_posix()}/{name}" for path in counts for name in PAGES}
    assert browsers <= set(pages)
    of_table = pages[f"entrants_open/{everything.as_posix()}/{TABLE_PAGE}"].decode()
    assert "TabArena-v0.2 leaderboard table" in of_table and "ToyTuned" in of_table
    assert "regression" in pages[f"entrants_open/{regression.as_posix()}/{WINRATE_PAGE}"].decode()
    random = cell_path(("random", "all", "all", "all"))
    assert counts[Path("entrants_open") / random] == 2, (
        "both datasets have random splits: the leaderboard of every dataset"
    )
    titled = pages[f"entrants_open/{random.as_posix()}/{TABLE_PAGE}"].decode()
    assert "leaderboard table — random" in titled and "leaderboard table — all" in of_table, "a page names its cell"

    few = write_website_grid(evaluated, catalog, tmp_path / "few", min_datasets=2, kinds=["system"])
    assert few and set(few.values()) == {2}
    assert {path.parts[-1] for path in few} == {"tasks_all"}, "a filter by task keeps one of the two datasets"
    assert not any(path.parts[0] == "entrants_models" for path in few), "a pool without two entries has no table"
    assert not (tmp_path / "few" / PAGES_FILE).exists(), "the pages are of one tuning view"
    with pytest.raises(ValueError, match="tuning view"):
        write_website_grid(evaluated, catalog, tmp_path / "few", pages=True)

    named = ["ToySystem (default)", "ToyTuned (default)", "ToyTuned (tuned@T)"]
    write_website_grid(evaluated, catalog, tmp_path / "named", entries=named)
    of_named = pd.read_csv(tmp_path / "named" / "entrants_open" / everything / LEADERBOARD_FILE)
    assert sorted(of_named.Model) == sorted(named), "the entries that were named, of every pool"


def test_a_table_that_cannot_be_computed_does_not_cost_the_other_tables(evaluation, tmp_path, monkeypatch):
    from tabarena.contexts.tabarena_v0pt2.website import pages as pages_module

    _, evaluated = evaluation
    catalog = TabArenaV0pt2Context(RELEASE, n_configs=2).catalog()
    counted = TabArenaV0pt2Context(RELEASE, n_configs=2).catalog(count_categories=True)
    pd.testing.assert_frame_equal(counted, catalog)  # the specs of a release of today state their category counts
    assert catalog.n_high_cardinality.notna().all()
    build = pages_module.website_pages

    def broken(rows, table, results, *, label=None, **options):
        if label == "regression":
            raise KeyError("no such column")
        return build(rows, table, results, label=label, **options)

    monkeypatch.setattr(pages_module, "website_pages", broken)
    with pytest.raises(RuntimeError, match=r"could not be computed.*\n.*tasks_regression: KeyError") as raised:
        write_website_grid(evaluated, catalog, tmp_path / "site", tuning="configs")

    assert isinstance(raised.value.__cause__, KeyError)
    written = json.loads((tmp_path / "site" / N_DATASETS_FILE).read_text())
    everything = cell_path(("all", "all", "all", "all")).as_posix()
    assert f"entrants_open/{everything}" in written and not any("tasks_regression" in path for path in written)
    assert set(written) == {
        path.parent.relative_to(tmp_path / "site").as_posix() for path in (tmp_path / "site").rglob(LEADERBOARD_FILE)
    }, "the index names the tables that are there"
    _, pages = read_page_pack(tmp_path / "site" / PAGES_FILE)
    assert {name.rsplit("/", 1)[0] for name in pages} == set(written)


def test_the_pages_of_a_leaderboard_have_its_points_and_its_win_rates(evaluation):
    _, evaluated = evaluation
    shown = view_entries(evaluated, "configs")
    leaderboard = evaluated.leaderboard(entries=shown, include_mrr=True)
    rows = website_rows(evaluated, leaderboard, tuning="configs")
    assert rows.set_index("entry").method.to_dict() == {
        f"{method} ({entry})": f"{method} ({name})"
        for method in ("ToySystem", "ToyTuned")
        for entry, name in (("default", "default"), ("tuned@2", "tuned"), ("tuned@2 + ensemble", "tuned + ensemble"))
    }

    points = pareto_points(rows).set_index(["method", "variant"])
    assert sorted(points.index) == sorted(
        (method, variant) for method in ("ToySystem", "ToyTuned") for variant in ("Default", "Tuned", "Tuned + Ens.")
    )
    by_entry = leaderboard.loc["ToyTuned (tuned@2)"]
    point = points.loc[("ToyTuned", "Tuned")]
    assert (point.elo, point.imp) == (by_entry.elo, pytest.approx(by_entry.improvability * 100))
    assert (point.x_deploy, point.x_infer_task_mean) == (by_entry.median_time_to_deploy_s_per_1k, by_entry.time_infer_s)
    assert not point.api and not point.imputed
    assert point.x_end_to_end_task_mean == pytest.approx(by_entry.time_to_deploy_s + by_entry.time_infer_s)
    assert point.x_end_to_end == by_entry.median_time_end_to_end_s_per_1k
    assert point.x_final_fit == by_entry.median_time_final_fit_s_per_1k
    assert list(points.columns[points.columns.str.startswith("x_")][:2]) == ["x_end_to_end", "x_end_to_end_mean"]
    assert not any(key.startswith(("x_train", "x_total")) or "machine" in key for key in points.columns)
    cells = evaluated.results[evaluated.results.method == "ToyTuned (tuned@2)"]
    assert np.allclose(cells.time_end_to_end_s, cells.time_to_deploy_s + cells.time_infer_s), "the total of a cell"
    n_train, n_test = (
        cells[f"{name}_s"] / cells[f"{name}_s_per_1k"] * 1000 for name in ("time_to_deploy", "time_infer")
    )
    per_1k = cells.time_end_to_end_s / (n_train + n_test) * 1000
    assert np.allclose(cells.time_end_to_end_s_per_1k, per_1k), "per 1,000 rows of train and test"
    per_dataset = cells.groupby("dataset").time_end_to_end_s_per_1k.mean()
    assert by_entry.median_time_end_to_end_s_per_1k == pytest.approx(per_dataset.median()), "the median over datasets"
    axes = pareto_axes()
    assert axes["x_cost_deploy"]["usd"] and "USD" in axes["x_cost_deploy_task_mean"]["axisLabel"]
    assert "usd" not in axes["x_deploy"], "a time axis states seconds"

    results = evaluated.view("headline", entries=shown)
    matrix = winrate_matrix(rows, results)
    assert sorted(matrix.index) == sorted(rows.method) and sorted(matrix.columns) == sorted(rows.method)
    off_diagonal = matrix.loc["ToySystem (default)", "ToyTuned (default)"]
    assert off_diagonal + matrix.loc["ToyTuned (default)", "ToySystem (default)"] == pytest.approx(1.0)

    table = website_leaderboard(evaluated, tuning="configs")
    pages = website_pages(rows, table, results, label="toys")
    assert set(pages) == set(PAGES)
    assert all(page.startswith(b"<!") and b"toys" in page for page in pages.values())

    no_predict_time = rows.assign(
        **{name: rows[name].where(rows.model != "ToySystem", 0.0) for name in rows if "time_infer" in name}
    )
    pareto = website_pages(no_predict_time, table, results)[PARETO_PAGE]
    assert b"ToySystem" in pareto, "a row without a time to predict is on the axes of the time to fit"


def test_the_entries_of_a_trajectory_are_those_of_a_method_over_config_counts(evaluation):
    assert trajectory_ks(1) == [] and trajectory_ks(2) == [2]
    assert trajectory_ks(25) == [2, 5, 10, 25] and trajectory_ks(30) == [2, 5, 10, 25, 30]
    assert trajectory_ks(4, (1, 2, 3, 9)) == [2, 3, 4], "the count a method runs ends its trajectory"

    store, _ = evaluation
    four = TabArenaV0pt2Context(RELEASE, n_configs=4)
    entries = four.entries(store, "ToyTuned", splits=TWO_SPLITS, ks=(2, 3))

    tuned = [f"ToyTuned (tuned@{k}{end})" for k in (2, 3, 4) for end in ("", " + ensemble")]
    assert sorted(entries.method.unique()) == sorted(["ToyTuned (default)", *tuned]), "no entry is under the budget"
    assert entries.groupby("method").size().eq(4).all(), "the default is there once per split"
    missing = entries.groupby("method").n_missing.max()
    assert (missing["ToyTuned (tuned@2)"], missing["ToyTuned (tuned@4)"]) == (0, 2), "two configs have a record"


def test_a_trajectory_has_a_point_per_config_count_in_every_view_of_the_grid(four_configs, tmp_path):
    context, store, leaderboard, over = four_configs
    counts = [("ToySystem", 1), ("ToySystem", 2), *(("ToyTuned", count) for count in (1, 2, 3, 4))]
    held = trajectory_entries(over)
    assert sorted(zip(held.base_method, held.n_configs, strict=True)) == counts

    points = trajectory_points(over).set_index(["method", "n_configs"])
    assert list(points.index) == counts
    of_points = over.leaderboard(partial=False, entries=list(held.entry), elo_kwargs={"BOOTSTRAP_ROUNDS": 1})
    for count in (2, 3, 4):
        on_leaderboard = of_points.loc[f"ToyTuned (tuned@{count} + ensemble)"]
        assert points.loc[("ToyTuned", count), "elo"] == pytest.approx(on_leaderboard.elo), "a point is its own entry"
    curves = per_dataset_trajectories(over).set_index(["dataset", "method", "n_configs"])
    assert sorted(curves.index) == sorted((dataset, *point) for dataset in DATASETS for point in counts)
    own = over.results[(over.results.method == "ToyTuned (tuned@3 + ensemble)") & (over.results.dataset == "toy_reg")]
    assert curves.loc[("toy_reg", "ToyTuned", 3), "err"] == pytest.approx(own.metric_error.mean())

    tasks = {"tasks": GRID_AXES["tasks"]}
    for view, options in (("eligible", {"eligible_for": ["ToyTuned"]}), ("common_support", {})):
        written = context.write_website_grid(
            store, leaderboard, tmp_path / view, view, axes=tasks, trajectories=over, **options
        )
        _, pages = read_page_pack(tmp_path / view / PAGES_FILE)
        assert written, f"the {view} view has tables"
        assert {name for name in pages if name.endswith(TRAJECTORY_PAGE)} == {
            f"{path.as_posix()}/{TRAJECTORY_PAGE}" for path in written
        }, f"every table of the {view} view has its trajectories"
    of_open = pages[f"entrants_open/{cell_path(('all',), tasks).as_posix()}/{TRAJECTORY_PAGE}"].decode()
    assert all(f'"n_configs": {count}' in of_open or f'"n_configs":{count}' in of_open for count in (2, 3, 4))


def test_the_trajectory_pages_are_of_the_evaluation_over_config_counts(evaluation, trajectories, tmp_path):
    store, evaluated = evaluation
    held = trajectory_entries(trajectories)
    assert sorted(zip(held.base_method, held.n_configs, strict=True)) == [
        (method, count) for method in ("ToySystem", "ToyTuned") for count in (1, 2)
    ]
    assert set(held.entry) == {
        f"{method} ({name})" for method in ("ToySystem", "ToyTuned") for name in ("default", "tuned@2 + ensemble")
    }, "a trajectory is the ensembled entry, from the default"

    points = trajectory_points(trajectories)
    assert points.attrs["n_datasets"] == len(DATASETS), "the datasets of the leaderboard of the points"
    assert list(zip(points.method, points.n_configs, strict=True)) == sorted(
        zip(held.base_method, held.n_configs, strict=True)
    )
    assert "variant" not in points
    leaderboard = trajectories.leaderboard(partial=False, entries=list(held.entry), elo_kwargs={"BOOTSTRAP_ROUNDS": 1})
    point = points.set_index(["method", "n_configs"]).loc[("ToyTuned", 2)]
    on_leaderboard = leaderboard.loc["ToyTuned (tuned@2 + ensemble)"]
    assert (point.elo, point.x_end_to_end) == (
        pytest.approx(on_leaderboard.elo),
        on_leaderboard.median_time_end_to_end_s_per_1k,
    )
    assert trajectory_points(trajectories, entries=["ToyTuned (default)"]).empty, "one point is no leaderboard"

    curves = per_dataset_trajectories(trajectories)
    assert len(curves) == 8 and set(curves.dataset) == set(DATASETS)
    own = trajectories.results[
        (trajectories.results.method == "ToyTuned (tuned@2 + ensemble)") & (trajectories.results.dataset == "toy_reg")
    ]
    curve = curves.set_index(["dataset", "method", "n_configs"]).loc[("toy_reg", "ToyTuned", 2)]
    assert (curve.err, curve.train_s) == (pytest.approx(own.metric_error.mean()), own.time_to_deploy_s.median())
    assert (curves.imp >= 0).all() and (curves.groupby("dataset").imp.min() < 100).all()
    assert set(per_dataset_trajectories(trajectories, entries=["ToyTuned (default)"]).n_configs) == {1}

    shown = view_entries(evaluated, "configs")
    rows = website_rows(evaluated, evaluated.leaderboard(entries=shown, include_mrr=True), tuning="configs")
    table = website_leaderboard(evaluated, tuning="configs")
    page = trajectory_page(points, table, label="toys")
    assert page.startswith(b"<!") and b"tuning trajectories" in page and b"toys" in page and b"ToyTuned" in page
    assert trajectory_page(points.iloc[:0], table) is None

    context = TabArenaV0pt2Context(RELEASE, n_configs=2)
    results = evaluated.view("headline", entries=shown)
    browser = per_dataset_page(rows, table, results, context.catalog(), trajectories=curves, label="toys")
    assert browser.startswith(b"<!") and b"per-dataset results" in browser
    assert b"toy_reg" in browser and b"ToyTuned" in browser and b"rmse" in browser
    assert per_dataset_page(rows, table, results, context.catalog()) is not None, "the browser needs no trajectory"

    counts = context.write_website_grid(store, evaluated, tmp_path / "site", trajectories=trajectories)
    _, pages = read_page_pack(tmp_path / "site" / PAGES_FILE)
    everything = cell_path(("all", "all", "all", "all"))
    assert {name for name in pages if name.endswith(TRAJECTORY_PAGE)} == {
        f"{path.as_posix()}/{TRAJECTORY_PAGE}" for path in counts
    }, "every table has the trajectories of its methods"
    regression = cell_path(("all", "all", "all", "regression"))
    of_models = pages[f"entrants_models/{regression.as_posix()}/{TRAJECTORY_PAGE}"].decode()
    assert "tuning trajectories — regression" in of_models
    assert '"ToyTuned"' in of_models and '"ToySystem"' not in of_models, "the methods of the pool"

    # the static figures across the filters, per pool
    figures = sorted(path.relative_to(tmp_path / "site").as_posix() for path in (tmp_path / "site").rglob("*.zip"))
    pools = sorted({path.parts[0] for path in counts})
    assert figures == [
        f"{pool}/{OVERVIEW_FOLDER}/{kind}_{metric}.png.zip"
        for pool in pools
        for kind in ("per_family", "per_model")
        for metric in ("elo", "improvability")
    ]
    assert not list((tmp_path / "site").rglob("*.png")) and not list((tmp_path / "site").rglob("*.pdf"))
    assert overview_label(everything.parts, GRID_AXES) is None, "a folder name is no key"
    assert overview_label(("all", "all", "all", "all"), GRID_AXES) == "full"
    assert overview_label(("temporal", "all", "all", "all"), GRID_AXES) == "temporal"
    assert overview_label(("all", "all", "all", "regression"), GRID_AXES) is None, "the tasks are no overview axis"
    assert overview_label(("temporal", "tiny", "all", "all"), GRID_AXES) is None, "two filters are no column"
    column = overview_frame(rows, 2).set_index("method")
    assert sorted(column.index) == ["ToySystem", "ToyTuned", "ToyTuned", "ToyTuned"], "a system is drawn once"
    assert column.loc["ToySystem", "method_subtype"] is None
    strongest = rows.set_index("entry").loc["ToySystem (tuned@2 + ensemble)"]
    assert column.loc["ToySystem", "elo"] == strongest.elo and set(column.n_datasets_total) == {2}
    assert sorted(column.loc["ToyTuned", "method_subtype"]) == ["default", "tuned", "tuned_ensemble"]
    with_curves = pages[f"entrants_open/{everything.as_posix()}/{PER_DATASET_PAGE}"]
    without = per_dataset_page(rows, table, results, context.catalog(), label="all")
    assert len(with_curves) > len(without), "the browser of the grid has the trajectory of a method on a dataset"
