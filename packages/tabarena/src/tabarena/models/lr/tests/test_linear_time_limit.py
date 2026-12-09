"""The fit of TabArena's LinearModel keeps to its time limit (the tests of AutoGluon's branch for the same change)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import Lasso, LogisticRegression, Ridge

from tabarena.models.lr import model as lr_model
from tabarena.models.lr.model import LinearModel


class _Clock:
    """Stands in for the `time` module of the linear model: time passes only while a solver iterates."""

    def __init__(self):
        self.now = 0.0
        self.fits: list[tuple[int, int]] = []  # (max_iter, iterations run) of every call to fit

    def time(self) -> float:
        return self.now

    def perf_counter(self) -> float:
        return self.now


def _timed(estimator_cls, clock: _Clock, seconds_per_iter: float):
    """The estimator with a `fit` that takes `seconds_per_iter` on the clock for every iteration it runs."""

    class Timed(estimator_cls):
        def fit(self, X, y, sample_weight=None):
            super().fit(X, y, sample_weight=sample_weight)
            num_iter = self.max_iter if self.n_iter_ is None else int(np.max(self.n_iter_))
            clock.now += seconds_per_iter * num_iter
            clock.fits.append((self.max_iter, num_iter))
            return self

    Timed.__name__ = estimator_cls.__name__
    return Timed


def _fit_on_clock(tmp_path, monkeypatch, estimator_cls, problem_type, X, y, seconds_per_iter, time_limit, **params):
    clock = _Clock()
    timed_cls = _timed(estimator_cls, clock, seconds_per_iter)
    monkeypatch.setattr(lr_model, "time", clock)
    monkeypatch.setattr(LinearModel, "_get_model_type", lambda self: timed_cls)
    hyperparameters = {"proc.skew_threshold": None, "random_state": 0, **params}
    model = LinearModel(path=str(tmp_path), problem_type=problem_type, hyperparameters=hyperparameters)
    model.fit(X=X, y=y, time_limit=time_limit)
    return model, clock


@pytest.fixture
def multiclass_data():
    X, y = make_classification(
        n_samples=600, n_features=20, n_informative=8, n_redundant=6, n_classes=3, random_state=0
    )
    return pd.DataFrame(X), pd.Series(y)


@pytest.fixture
def lasso_data():
    X, y = make_regression(n_samples=300, n_features=40, n_informative=10, effective_rank=5, noise=1.0, random_state=0)
    return pd.DataFrame(X), pd.Series(y)


def _assert_staged_within(clock: _Clock, model: LinearModel, time_limit: float):
    stages = [max_iter for max_iter, _ in clock.fits]
    assert clock.now <= time_limit
    # the limit is used and not only respected
    assert clock.now >= 0.5 * time_limit
    assert stages[0] == 1
    assert len(stages) > 2
    for position in range(1, len(stages)):
        assert stages[position] <= sum(stages[:position])
    assert model.params_trained["max_iter"] == sum(stages)


def test_linear_without_time_limit_fits_in_one_piece(tmp_path, monkeypatch, multiclass_data):
    X, y = multiclass_data
    model, clock = _fit_on_clock(tmp_path, monkeypatch, LogisticRegression, "multiclass", X, y, 1.0, None)
    assert [max_iter for max_iter, _ in clock.fits] == [10000]
    assert model.params_trained["max_iter"] == 10000


def test_linear_classification_stays_within_a_tight_time_limit(tmp_path, monkeypatch, multiclass_data):
    X, y = multiclass_data
    unlimited, clock = _fit_on_clock(tmp_path / "u", monkeypatch, LogisticRegression, "multiclass", X, y, 1.0, None)
    seconds_unlimited = clock.now
    assert seconds_unlimited > 15

    model, clock = _fit_on_clock(tmp_path / "l", monkeypatch, LogisticRegression, "multiclass", X, y, 1.0, 10.5)
    _assert_staged_within(clock, model, time_limit=10.5)
    # every stage continues from the one before: the model is no worse than a third of the way to the full fit
    score, score_unlimited = model.score(X, y), unlimited.score(X, y)
    assert score > 0.5
    assert score_unlimited - score < 0.1


def test_linear_far_time_limit_gives_the_fit_without_a_limit(tmp_path, monkeypatch, multiclass_data):
    X, y = multiclass_data
    unlimited, _ = _fit_on_clock(tmp_path / "u", monkeypatch, LogisticRegression, "multiclass", X, y, 0.001, None)
    model, clock = _fit_on_clock(tmp_path / "l", monkeypatch, LogisticRegression, "multiclass", X, y, 0.001, 100)
    # one iteration to measure, then the fit starts over and converges inside its first stage
    assert [max_iter for max_iter, _ in clock.fits] == [1, 100]
    assert clock.fits[1][1] < 100
    np.testing.assert_allclose(model.model.coef_, unlimited.model.coef_, rtol=1e-10)
    np.testing.assert_allclose(model.model.intercept_, unlimited.model.intercept_, rtol=1e-10)
    assert model.params_trained["max_iter"] == 100


def test_linear_max_iter_of_one_under_a_time_limit_is_one_fit(tmp_path, monkeypatch, multiclass_data):
    X, y = multiclass_data
    model, clock = _fit_on_clock(tmp_path, monkeypatch, LogisticRegression, "multiclass", X, y, 0.001, 100, max_iter=1)
    assert clock.fits == [(1, 1)]
    assert model.params_trained["max_iter"] == 1


def test_linear_long_fit_under_a_far_time_limit_converges_in_growing_stages(tmp_path, monkeypatch):
    X, y = make_classification(n_samples=600, n_features=20, n_informative=8, n_redundant=6, random_state=0)
    X, y = pd.DataFrame(X), pd.Series(y)
    params = dict(penalty="L1")  # saga needs several hundred passes here
    unlimited, clock = _fit_on_clock(
        tmp_path / "u", monkeypatch, LogisticRegression, "binary", X, y, 0.001, None, **params
    )
    assert clock.fits[0][1] > 300

    model, clock = _fit_on_clock(tmp_path / "l", monkeypatch, LogisticRegression, "binary", X, y, 0.001, 1000, **params)
    stages = [max_iter for max_iter, _ in clock.fits]
    assert stages[:4] == [1, 100, 100, 200]
    assert clock.fits[-1][1] < stages[-1]  # the last stage converged
    np.testing.assert_allclose(model.model.coef_, unlimited.model.coef_, atol=5e-3)
    assert model.params_trained["max_iter"] == sum(stages[1:])


def test_linear_lasso_stays_within_a_tight_time_limit(tmp_path, monkeypatch, lasso_data):
    X, y = lasso_data
    params = dict(penalty="L1", alpha=1e-4)
    _, clock = _fit_on_clock(tmp_path / "u", monkeypatch, Lasso, "regression", X, y, 1.0, None, **params)
    assert clock.now > 15

    model, clock = _fit_on_clock(tmp_path / "l", monkeypatch, Lasso, "regression", X, y, 1.0, 10.5, **params)
    _assert_staged_within(clock, model, time_limit=10.5)
    assert np.isfinite(model.predict(X)).all()


@pytest.mark.parametrize(
    ("estimator_cls", "problem_type", "params"),
    [
        (LogisticRegression, "multiclass", {}),
        (Lasso, "regression", {"penalty": "L1"}),
    ],
)
def test_linear_raises_when_one_iteration_exceeds_the_time_limit(
    tmp_path, monkeypatch, multiclass_data, lasso_data, estimator_cls, problem_type, params
):
    from autogluon.core.utils.exceptions import TimeLimitExceeded

    X, y = multiclass_data if problem_type == "multiclass" else lasso_data
    with pytest.raises(TimeLimitExceeded):
        _fit_on_clock(tmp_path, monkeypatch, estimator_cls, problem_type, X, y, 50.0, 10.5, **params)


def test_linear_solver_without_warm_start_fits_in_one_piece(tmp_path, monkeypatch):
    X, y = make_classification(n_samples=300, n_features=10, random_state=0)
    X, y = pd.DataFrame(X), pd.Series(y)
    _, clock = _fit_on_clock(tmp_path, monkeypatch, LogisticRegression, "binary", X, y, 1.0, 10.5, solver="liblinear")
    assert [max_iter for max_iter, _ in clock.fits] == [10000]


def _categorical_regression_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({f"c{i}": pd.Categorical(rng.integers(0, 60, size=500)) for i in range(4)})
    y = pd.Series(rng.normal(size=500) + X["c0"].cat.codes.to_numpy() * 0.1)
    return X, y


def test_linear_ridge_on_sparse_data_limits_its_iterations_to_the_time_left(tmp_path, monkeypatch):
    X, y = _categorical_regression_data()
    monkeypatch.setattr(LinearModel, "_seconds_per_product_pair", staticmethod(lambda X: 0.5))
    model, clock = _fit_on_clock(tmp_path / "limit", monkeypatch, Ridge, "regression", X, y, 0.0, 10.5)
    # half of the 10.3 seconds left, at half a second per iteration
    assert [max_iter for max_iter, _ in clock.fits] == [10]
    assert model.params_trained["max_iter"] == 10

    model, clock = _fit_on_clock(tmp_path / "far", monkeypatch, Ridge, "regression", X, y, 0.0, 100000)
    assert [max_iter for max_iter, _ in clock.fits] == [10000]

    model, clock = _fit_on_clock(tmp_path / "none", monkeypatch, Ridge, "regression", X, y, 0.0, None)
    assert [max_iter for max_iter, _ in clock.fits] == [10000]

    from autogluon.core.utils.exceptions import TimeLimitExceeded

    monkeypatch.setattr(LinearModel, "_seconds_per_product_pair", staticmethod(lambda X: 100.0))
    with pytest.raises(TimeLimitExceeded):
        _fit_on_clock(tmp_path / "slow", monkeypatch, Ridge, "regression", X, y, 0.0, 10.5)


def test_linear_ridge_on_dense_data_is_solved_directly(tmp_path, monkeypatch):
    X, y = make_regression(n_samples=100, n_features=10, random_state=0)
    monkeypatch.setattr(LinearModel, "_seconds_per_product_pair", staticmethod(lambda X: 100.0))
    _, clock = _fit_on_clock(tmp_path, monkeypatch, Ridge, "regression", pd.DataFrame(X), pd.Series(y), 0.0, 10.5)
    assert [max_iter for max_iter, _ in clock.fits] == [10000]


def test_linear_seconds_per_product_pair_is_measured_on_the_data():
    import scipy.sparse

    X = scipy.sparse.random(200, 50, density=0.1, format="csr", random_state=0)
    seconds = LinearModel._seconds_per_product_pair(X)
    assert 0 <= seconds < 1
