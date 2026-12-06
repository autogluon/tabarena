"""LightGBM-Prep-FTE: portfolio integrity, registration as config-systems, label isolation of TabPrep, row
independence.

Everything runs on CPU on small synthetic frames.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from autogluon.core.metrics import get_metric

from tabarena.models import get_model_registry
from tabarena.models.lgbm_prep_fte import _tabprep
from tabarena.models.lgbm_prep_fte.hpo import N_CONFIGS, gen_lgbm_prep_fte25, gen_lgbm_prep_fte200, load_configs
from tabarena.models.lgbm_prep_fte.model import TABPREP_BYTES_PER_CELL, LGBMPrepFTE25Model, LGBMPrepModel

METRICS = {"binary": "log_loss", "multiclass": "log_loss", "regression": "rmse"}


def _tabprep_config(arena: str = "beyondarena") -> dict:
    return next(c for c in load_configs(arena) if c["tabprep_enabled"])


def _frame(problem_type: str, n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Numeric and categorical features with a target that depends on both, in AutoGluon's label space."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"n{i}": rng.normal(size=n) for i in range(4)})
    X["c0"] = pd.Categorical(rng.choice(list("abcde"), n))
    X["c1"] = pd.Categorical(rng.choice(list("xyz"), n))
    signal = X["n0"].to_numpy() + 1.5 * (X["c0"] == "a").to_numpy() - 0.5 * X["n1"].to_numpy()
    signal = signal + rng.normal(0, 0.5, n)
    if problem_type == "binary":
        y = (signal > 0).astype(int)
    elif problem_type == "multiclass":
        y = np.digitize(signal, np.quantile(signal, [1 / 3, 2 / 3]))
    else:
        y = signal
    return X, pd.Series(y, name="target")


def _fit_child(X_train, y_train, X_val, y_val, *, problem_type: str, path, config: dict | None = None):
    """One bag child (``LGBMPrepModel``) fitted the way the bag fits it: training rows plus its inner fold."""
    config = _tabprep_config() if config is None else config
    model = LGBMPrepModel(
        path=str(path),
        name="child",
        problem_type=problem_type,
        eval_metric=get_metric(METRICS[problem_type], problem_type),
        hyperparameters=copy.deepcopy(config),
    )
    model.fit(
        X=X_train,
        y=y_train,
        X_val=X_val,
        y_val=y_val,
        total_resources={"num_cpus": 1, "num_gpus": 0},
    )
    return model


def _tabprep_view(model: LGBMPrepModel, X: pd.DataFrame) -> pd.DataFrame:
    """The features a fitted child hands to LightGBM for ``X``: AutoGluon preprocessing, TabPrep, the cap."""
    return model.tabprep_.transform(model.preprocess(X)).loc[:, model.selected_columns_]


def _chunks(X: pd.DataFrame, size: int) -> list[pd.DataFrame]:
    return [X.iloc[i : i + size] for i in range(0, len(X), size)]


# -- 1. portfolio integrity and registration ----------------------------------------------------


@pytest.mark.parametrize(("arena", "n_tabprep"), [("tabarena", 54), ("beyondarena", 8)])
def test_portfolio_size_and_tabprep_count(arena, n_tabprep):
    configs = load_configs(arena)
    assert len(configs) == N_CONFIGS[arena]
    assert sum(c["tabprep_enabled"] for c in configs) == n_tabprep
    config_ids = [c["config_id"] for c in configs[1:]]
    assert len(set(config_ids)) == len(config_ids)
    for config in configs[1:]:
        assert set(config) == {"config_id", "tabprep_enabled", "lightgbm"} | (
            {"tabprep"} if config["tabprep_enabled"] else set()
        )
        # TabArena assigns the seeds: no config carries its own.
        assert "random_state" not in config["lightgbm"] and "seed" not in config["lightgbm"]


def test_beyondarena_runs_the_first_configs_of_the_tabarena_portfolio():
    assert load_configs("beyondarena") == load_configs("tabarena")[: N_CONFIGS["beyondarena"]]


def test_first_config_is_the_plain_lightgbm_default():
    assert load_configs("tabarena")[0] == {"config_id": None, "tabprep_enabled": False, "lightgbm": {}}


@pytest.mark.parametrize(
    ("generator", "model_cls", "n_configs"),
    [(gen_lgbm_prep_fte200, LGBMPrepModel, 201), (gen_lgbm_prep_fte25, LGBMPrepFTE25Model, 26)],
)
def test_generators_run_every_config_of_the_portfolio_and_nothing_else(generator, model_cls, n_configs):
    experiments = generator.generate_all_bag_experiments(num_random_configs=0)
    assert len(experiments) == n_configs
    assert experiments[0].name == f"{model_cls.ag_name}_c1_BAG_L1"
    assert {e.method_kwargs["model_cls"] for e in experiments} == {model_cls}


@pytest.mark.parametrize("method", ["LightGBM-Prep-FTE200", "LightGBM-Prep-FTE25"])
def test_each_arena_portfolio_is_registered_as_a_config_system(method):
    metadata = get_model_registry()[method].method_metadata
    assert metadata.is_config_system
    assert metadata.display_name == method


# -- 2. validation labels are only for scoring ------------------------------------------------


@pytest.fixture
def small_cap(monkeypatch):
    """A feature cap below TabPrep's output, so the y-dependent Spearman selection is part of the fit."""
    monkeypatch.setattr(_tabprep, "FEATURE_CAP", 12)


@pytest.mark.parametrize(
    ("problem_type", "arena"),
    [("binary", "beyondarena"), ("multiclass", "beyondarena"), ("regression", "beyondarena"), ("binary", "tabarena")],
)
def test_tabprep_features_do_not_depend_on_inner_validation_labels(small_cap, tmp_path, problem_type, arena):
    """A bag child's TabPrep (target encoding, feature cap) sees only its training labels.

    Refitting with the inner validation fold's labels permuted (and, for classification, relabelled) must give
    the same kept columns and the same transformed features for the validation rows and for unseen rows.
    """
    X, y = _frame(problem_type)
    train, val, probe = slice(0, 120), slice(120, 160), slice(160, 200)
    config = _tabprep_config(arena)
    rng = np.random.default_rng(1)
    y_val = y.iloc[val]
    other_y_val = pd.Series(rng.permutation(y_val.to_numpy()), index=y_val.index)
    if problem_type == "binary":
        other_y_val = 1 - other_y_val
    elif problem_type == "regression":
        other_y_val = other_y_val * 10.0 + 3.0

    fits = [
        _fit_child(
            X.iloc[train],
            y.iloc[train],
            X.iloc[val],
            labels,
            problem_type=problem_type,
            path=tmp_path / name,
            config=config,
        )
        for name, labels in [("a", y_val), ("b", other_y_val)]
    ]
    a, b = fits
    assert a.prep_report_["feature_cap_applied"]
    assert len(a.selected_columns_) == 12
    assert a.selected_columns_ == b.selected_columns_
    for rows in (val, probe):
        pd.testing.assert_frame_equal(_tabprep_view(a, X.iloc[rows]), _tabprep_view(b, X.iloc[rows]))


def test_tabprep_features_do_depend_on_training_labels(small_cap, tmp_path):
    """Control for the test above: the same comparison does see a change of the *training* labels."""
    X, y = _frame("binary")
    train, val = slice(0, 120), slice(120, 160)
    flipped = 1 - y.iloc[train]
    flipped.iloc[::3] = y.iloc[train].iloc[::3]  # flip two thirds: not a mere relabelling of the classes
    a = _fit_child(X.iloc[train], y.iloc[train], X.iloc[val], y.iloc[val], problem_type="binary", path=tmp_path / "a")
    b = _fit_child(X.iloc[train], flipped, X.iloc[val], y.iloc[val], problem_type="binary", path=tmp_path / "b")
    view_a, view_b = _tabprep_view(a, X.iloc[val]), _tabprep_view(b, X.iloc[val])
    assert a.selected_columns_ != b.selected_columns_ or not view_a.equals(view_b)


def test_tabprep_frames_fit_ignores_the_rows_it_only_transforms(small_cap):
    """``tabprep_frames`` fits on ``train`` alone: what the scored frame contains does not change the fit."""
    X, y = _frame("binary")
    train, probe = X.iloc[:120], X.iloc[160:]
    hps = _tabprep_config()["tabprep"]
    outputs = [
        _tabprep.tabprep_frames({"train": train, "val": val}, y.iloc[:120].to_numpy(), "binary", hps, num_cpus=1)
        for val in (X.iloc[120:160], X.iloc[120:160].sample(frac=1.0, random_state=0).iloc[:7])
    ]
    (frames_a, _, prep_a, selected_a), (frames_b, _, prep_b, selected_b) = outputs
    assert selected_a == selected_b
    pd.testing.assert_frame_equal(frames_a["train"], frames_b["train"])
    pd.testing.assert_frame_equal(
        prep_a.transform(probe).loc[:, selected_a], prep_b.transform(probe).loc[:, selected_b]
    )


# -- 3. row-independent transforms and predictions --------------------------------------------


@pytest.fixture(scope="module")
def fitted_child(tmp_path_factory):
    X, y = _frame("multiclass")
    model = _fit_child(
        X.iloc[:120],
        y.iloc[:120],
        X.iloc[120:160],
        y.iloc[120:160],
        problem_type="multiclass",
        path=tmp_path_factory.mktemp("child"),
    )
    return model, X.iloc[160:]


@pytest.mark.parametrize("chunk", [1, 7])
def test_tabprep_transform_is_row_independent(fitted_child, chunk):
    model, X_test = fitted_child
    whole = _tabprep_view(model, X_test)
    pieces = pd.concat([_tabprep_view(model, part) for part in _chunks(X_test, chunk)])
    pd.testing.assert_frame_equal(whole, pieces)


@pytest.mark.parametrize("chunk", [1, 7])
def test_child_predict_proba_is_row_independent(fitted_child, chunk):
    model, X_test = fitted_child
    whole = np.asarray(model.predict_proba(X_test))
    pieces = np.concatenate([np.asarray(model.predict_proba(part)) for part in _chunks(X_test, chunk)])
    np.testing.assert_allclose(whole, pieces, rtol=0, atol=1e-12)


# -- 4. memory estimate ---------------------------------------------------------------------------


def test_memory_estimate_covers_the_tabprep_budget_so_large_tables_fit_fewer_folds(tmp_path):
    """A TabPrep config's estimate is its column budget times the rows; the plain default keeps LightGBM's.

    At the size of the BeyondArena tables that ran out of memory (about 250k training rows, 120 columns), the
    estimate must exceed an eighth of a 64 GB node, so the bag fits fewer than 8 folds at once.
    """
    X, y = _frame("binary", n=1000)
    estimates = {}
    for name, config in [("plain", load_configs("beyondarena")[0]), ("tabprep", _tabprep_config())]:
        model = LGBMPrepFTE25Model(
            path=str(tmp_path / name),
            name=name,
            problem_type="binary",
            eval_metric=get_metric("log_loss", "binary"),
            hyperparameters=copy.deepcopy(config),
        )
        model.initialize(X=X, y=y)
        estimates[name] = model.estimate_memory_usage(X=X, y=y)
    tabprep = _tabprep_config()["tabprep"]
    generated = sum(
        int(tabprep[key]) for key in ("groupby_max_feats", "oafe_max_feats", "cat_combine_max_feats", "rsfc_n_subsets")
    )
    assert estimates["tabprep"] == TABPREP_BYTES_PER_CELL * len(X) * (X.shape[1] + generated)
    assert estimates["plain"] < estimates["tabprep"]
    assert TABPREP_BYTES_PER_CELL * 250_000 * (120 + generated) > 64 * 1024**3 / 8
