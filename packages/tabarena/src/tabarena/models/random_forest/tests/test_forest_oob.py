"""The out-of-bag predictions of the forest models: those of sklearn, from threads and without copies of wide data."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor

from tabarena.models.extra_trees.model import XTModel
from tabarena.models.random_forest import model as rf_model
from tabarena.models.random_forest.model import RFModel, forest_oob_predictions

# The id is not the problem type: the suite skips every test with the keyword "regression" unless asked for them.
KINDS = [pytest.param("regression", id="value"), "binary", "multiclass"]
FORESTS = {
    "regression": (RandomForestRegressor, ExtraTreesRegressor),
    "binary": (RandomForestClassifier, ExtraTreesClassifier),
    "multiclass": (RandomForestClassifier, ExtraTreesClassifier),
}


def _data(kind: str, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    signal = X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.3, size=n)
    if kind == "regression":
        return X, signal
    if kind == "binary":
        return X, (signal > 0).astype(int)
    return X, np.digitize(signal, [-0.5, 0.5])


def _of_sklearn(forest, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    plain = isinstance(getattr(forest, "n_classes_", None), (int, np.integer))
    if plain:  # sklearn reads a count per output here, as inside its fit
        forest.n_classes_ = [forest.n_classes_]
    try:
        return forest._compute_oob_predictions(X, np.reshape(y, (-1, 1)).astype(np.float64))
    finally:
        if plain:
            forest.n_classes_ = forest.n_classes_[0]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("which", [0, 1], ids=["rf", "xt"])
@pytest.mark.parametrize("copy_max_bytes", [0, 2**40], ids=["in_place", "copies"])
@pytest.mark.parametrize("n_jobs", [1, 3])
def test_the_predictions_are_those_of_sklearn(kind, which, copy_max_bytes, n_jobs):
    X, y = _data(kind)
    forest = FORESTS[kind][which](n_estimators=25, bootstrap=True, n_jobs=n_jobs, random_state=0).fit(X, y)
    expected = _of_sklearn(forest, X, y)
    assert np.array_equal(forest_oob_predictions(forest, X, copy_max_bytes=copy_max_bytes), expected)


@pytest.mark.parametrize("kind", KINDS)
def test_the_predictions_follow_the_weights_and_the_sample_size_of_the_fit(kind):
    X, y = _data(kind)
    weights = np.random.default_rng(1).uniform(0.2, 3.0, size=len(X))
    forest = FORESTS[kind][0](n_estimators=25, bootstrap=True, max_samples=0.5, n_jobs=2, random_state=0)
    forest.fit(X, y, sample_weight=weights)
    for copy_max_bytes in (0, 2**40):
        assert np.array_equal(
            forest_oob_predictions(forest, X, copy_max_bytes=copy_max_bytes), _of_sklearn(forest, X, y)
        )


def test_a_row_in_every_bag_is_averaged_over_one_tree_as_in_sklearn():
    X, y = _data("regression", n=30)
    forest = RandomForestRegressor(n_estimators=2, bootstrap=True, random_state=0).fit(X, y)
    with pytest.warns(UserWarning, match="do not have OOB scores"):
        expected = _of_sklearn(forest, X, y)
    with pytest.warns(UserWarning, match="do not have OOB scores"):
        assert np.array_equal(forest_oob_predictions(forest, X), expected)


def test_the_memory_of_the_predictions_bounds_the_threads(monkeypatch):
    X, y = _data("multiclass")
    forest = RandomForestClassifier(n_estimators=24, bootstrap=True, n_jobs=4, random_state=0).fit(X, y)
    seen = []

    class Recording(joblib.Parallel):
        def __init__(self, n_jobs, **kwargs):
            seen.append(n_jobs)
            super().__init__(n_jobs=n_jobs, **kwargs)

    monkeypatch.setattr("joblib.Parallel", Recording)
    monkeypatch.setattr(rf_model, "OOB_PREDICTIONS_MAX_BYTES", len(X) * 3 * 8 * 2)  # two trees at a time
    assert np.array_equal(forest_oob_predictions(forest, X), _of_sklearn(forest, X, y))
    assert seen == [2]


def test_sparse_data_is_left_to_sklearn():
    from scipy.sparse import csr_matrix

    X, y = _data("binary")
    forest = RandomForestClassifier(n_estimators=10, bootstrap=True, random_state=0).fit(X, y)
    assert forest_oob_predictions(forest, csr_matrix(X)) is None


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("model_cls", [RFModel, XTModel])
def test_the_model_returns_the_out_of_bag_predictions_of_its_forest(kind, model_cls, tmp_path):
    X, y = _data(kind)
    frame, target = pd.DataFrame(X, columns=list("abcdef")), pd.Series(y)
    metric = {"regression": "rmse", "binary": "accuracy", "multiclass": "accuracy"}[kind]
    model = model_cls(
        path=str(tmp_path),
        name="forest",
        problem_type=kind,
        eval_metric=metric,
        hyperparameters={"n_estimators": 80, "n_jobs": 2},
    )
    model.fit(X=frame, y=target)
    forest = model.model
    expected = _of_sklearn(forest, np.asarray(model.preprocess(frame), dtype=np.float32), y)
    oof = model.predict_proba_oof(X=frame, y=target)
    if kind == "regression":
        assert np.allclose(oof, expected[:, 0, 0])
    elif kind == "binary":
        assert np.allclose(oof, expected[:, 1, 0])
    else:
        assert np.allclose(oof, expected[:, :, 0])
    assert getattr(forest, "oob_decision_function_", None) is None and getattr(forest, "oob_prediction_", None) is None


def _fitted(model_cls, tmp_path, kind: str, n_estimators: int, weights=None):
    X, y = _data(kind)
    frame, target = pd.DataFrame(X, columns=list("abcdef")), pd.Series(y)
    metric = {"regression": "rmse", "binary": "accuracy", "multiclass": "accuracy"}[kind]
    model = model_cls(
        path=str(tmp_path),
        name="forest",
        problem_type=kind,
        eval_metric=metric,
        hyperparameters={"n_estimators": n_estimators, "n_jobs": 2},
    )
    model.fit(X=frame, y=target, sample_weight=weights)
    return model, frame, target


@pytest.mark.parametrize("kind", KINDS)
def test_a_forest_this_does_not_cover_is_left_to_sklearn(kind, tmp_path, monkeypatch):
    model, frame, target = _fitted(RFModel, tmp_path, kind, 80)
    with_threads = model.predict_proba_oof(X=frame, y=target)
    monkeypatch.setattr(rf_model, "forest_oob_predictions", lambda forest, X: None)
    assert np.array_equal(model.predict_proba_oof(X=frame, y=target), with_threads)


@pytest.mark.parametrize("weighted", [False, True])
def test_a_row_no_tree_of_a_small_value_forest_left_out_gets_the_mean_of_the_others(weighted, tmp_path):
    weights = np.random.default_rng(1).uniform(0.2, 3.0, size=400) if weighted else None
    model, frame, target = _fitted(RFModel, tmp_path, "regression", 5, weights)
    forest = model.model
    in_every_bag = np.ones(len(frame), dtype=bool)
    for sampled in forest.estimators_samples_:  # the public view of the bags sklearn drew
        in_every_bag &= np.bincount(sampled, minlength=len(frame)) > 0
    assert 0 < in_every_bag.sum() < len(frame)
    with pytest.warns(UserWarning, match="do not have OOB scores"):
        expected = _of_sklearn(forest, np.asarray(model.preprocess(frame), dtype=np.float32), target.to_numpy())[
            :, 0, 0
        ]
    with pytest.warns(UserWarning, match="do not have OOB scores"):
        oof = model.predict_proba_oof(X=frame, y=target)
    assert np.allclose(oof[~in_every_bag], expected[~in_every_bag], rtol=1e-6)  # the model returns float32
    assert np.allclose(oof[in_every_bag], expected[~in_every_bag].mean())
