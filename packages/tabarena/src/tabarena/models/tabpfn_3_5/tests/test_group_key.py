"""TabPFN-3.5 reads the group of a row: a feature of the special type ``S_GROUP_KEY`` reaches tabpfn as ``group_col``.

The fits run tabpfn on the CPU with the checkpoint of the local tabpfn cache and are skipped without it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from autogluon.common.features.feature_metadata import FeatureMetadata
from autogluon.common.features.types import S_GROUP_KEY

from tabarena.models._tabpfn_checkpoints import checkpoint_path
from tabarena.models.tabpfn_3_5.model import TabPFN35Model
from tabarena.pipeline.elements.features import GROUP_KEY, group_key_codes

N_GROUPS, PER_GROUP, N_FIT_GROUPS = 24, 8, 18


def _rows(problem: str, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Rows in groups whose label has a shift of its group, with the group names; the last groups are not fitted."""
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(N_GROUPS), PER_GROUP)
    X = pd.DataFrame(rng.normal(size=(len(group), 4)), columns=list("abcd"))
    X["kind"] = pd.Series(rng.choice(["u", "v", "w"], size=len(group)), dtype="category")
    signal = X["a"] + 3 * rng.normal(size=N_GROUPS)[group] + rng.normal(scale=0.2, size=len(group))
    y = signal if problem == "regression" else (signal > 0).astype(int)
    names = pd.Series([f"site {g}" for g in group])
    order = rng.permutation(len(group))  # a run hands its rows in a random order
    return X.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True), names.iloc[order]


def _keyed(X: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    return X.assign(**{GROUP_KEY: group_key_codes(names)})


def _fit(tmp_path, name: str, X: pd.DataFrame, y: pd.Series, problem: str) -> TabPFN35Model:
    metadata = FeatureMetadata.from_df(X)
    if GROUP_KEY in X.columns:
        metadata = metadata.add_special_types({GROUP_KEY: [S_GROUP_KEY]})
    model = TabPFN35Model(
        path=str(tmp_path / name), name=name, problem_type=problem, hyperparameters={"n_estimators": 2}
    )
    model.fit(X=X, y=y, feature_metadata=metadata, num_cpus=4, num_gpus=0)
    return model


def _needs_group_col() -> None:
    tabpfn = pytest.importorskip("tabpfn")
    import inspect

    if "group_col" not in inspect.signature(tabpfn.TabPFNRegressor.__init__).parameters:
        pytest.skip("tabpfn before 10.0.0 has no group_col")
    if not Path(checkpoint_path(TabPFN35Model.default_checkpoint)).exists():
        pytest.skip("the TabPFN-3.5 checkpoint is not in the local tabpfn cache")


@pytest.mark.parametrize("problem", ["regression", "binary"])
def test_the_group_key_is_the_group_col_of_tabpfn_and_a_row_is_predicted_from_the_fit_rows_and_itself(
    tmp_path, problem
):
    _needs_group_col()
    X, y, names = _rows(problem)
    fitted_groups = {f"site {g}" for g in range(N_FIT_GROUPS)}
    fit = names.isin(fitted_groups).to_numpy()
    half = fit & (np.arange(len(X)) % 2 == 0)  # the rows of the fit: half the rows of each fitted group
    later = ~half  # rows of fitted groups and rows of groups the fit did not see
    keyed = _keyed(X, names)

    model = _fit(tmp_path, "keyed", keyed[half], y[half], problem)
    assert model.model.group_col == GROUP_KEY
    assert model.model.group_encoder_.group_columns_ == [GROUP_KEY]
    assert len(model.model.group_encoder_.keys_) == N_FIT_GROUPS
    out = np.asarray(model.predict_proba(keyed[later]))
    assert np.isfinite(out).all() and len(out) == later.sum()

    # the key is read: the same rows without it are predicted otherwise
    plain = _fit(tmp_path, "plain", X[half], y[half], problem)
    assert plain.model.group_col is None
    plain_out = np.asarray(plain.predict_proba(X[later]))
    assert np.abs(out - plain_out).max() > 0.2

    # a row is predicted from the fit rows and itself: alone it gets the output it has among the other rows,
    # up to what the size of a batch moves any prediction of tabpfn (0.002 here, with and without the key)
    some = np.flatnonzero(later)[[0, 5, 40, 77]]
    among = np.isin(np.flatnonzero(later), some)
    alone = np.concatenate([np.asarray(model.predict_proba(keyed.iloc[[row]])) for row in some])
    assert np.allclose(alone, out[among], atol=0.02)
    plain_alone = np.concatenate([np.asarray(plain.predict_proba(X.iloc[[row]])) for row in some])
    assert np.abs(alone - out[among]).max() < 5 * np.abs(plain_alone - plain_out[among]).max() + 1e-3

    # the names say nothing: other names for the same groups give the same fit and the same predictions
    renamed = _keyed(X, names.map(lambda name: f"another name of {name[::-1]}"))
    assert not set(renamed[GROUP_KEY]) & set(keyed[GROUP_KEY])
    again = _fit(tmp_path, "renamed", renamed[half], y[half], problem)
    assert np.allclose(np.asarray(again.predict_proba(renamed[later])), out, atol=1e-5)

    # a group the fit did not see is a missing group: any unseen name gives the same output
    unseen = (~fit)[later]
    other = keyed[later].assign(**{GROUP_KEY: lambda rows: rows[GROUP_KEY].where(~unseen, 7)})
    assert np.allclose(np.asarray(model.predict_proba(other)), out, atol=1e-5)


class _NoGroupCol:
    def __init__(self, model_path=None, device=None, categorical_features_indices=None, random_state=None, **given):
        self.given, self.device = given, "cpu"

    def fit(self, X, y):
        self.columns = list(X.columns)
        return self


def test_a_tabpfn_without_group_col_fits_without_a_key_and_refuses_one(tmp_path, monkeypatch):
    monkeypatch.setitem(os.environ, "TABPFN_MODEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(TabPFN35Model, "_get_model_class", lambda self: _NoGroupCol)
    X, y, names = _rows("regression")
    plain = _fit(tmp_path, "plain", X, y, "regression")
    assert plain.model.columns == list(X.columns) and "group_col" not in plain.model.given
    with pytest.raises(RuntimeError, match="tabpfn>=10.0.0"):
        _fit(tmp_path, "keyed", _keyed(X, names), y, "regression")
