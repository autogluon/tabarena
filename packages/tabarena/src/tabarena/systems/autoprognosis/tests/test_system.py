from __future__ import annotations

import pickle

import numpy as np
import pytest
from autogluon.core.metrics import get_metric
from autogluon.core.utils.exceptions import TimeLimitExceeded
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from tabarena.systems import get_system_registry
from tabarena.systems.autoprognosis import AutoPrognosisSystemModel


@pytest.mark.parametrize(("kind", "metric", "k"), [("binary", "roc_auc", 2), ("multiclass", "log_loss", 3)])
def test_fit_and_predict(kind, metric, k):
    pytest.importorskip("autoprognosis")
    X, y = load_iris(as_frame=True, return_X_y=True)
    X, y = X[y < k].copy(), y[y < k].astype(str)
    X["mixed"] = np.where(X.iloc[:, 0] > 5, "a", "b")
    X.iloc[::8, 1] = np.nan
    train, test, labels, _ = train_test_split(X, y, test_size=0.2, random_state=23, stratify=y)
    estimator = AutoPrognosisSystemModel(
        problem_type=kind, eval_metric=get_metric(metric), fit_kwargs={"num_cpus": 1, "time_limit": 120}
    )
    estimator.fit(train, labels)
    assert len(estimator._estimator.source_weights_) == 250
    assert estimator._estimator.metric == ("aucroc" if k == 2 else "neg_log_loss")
    p = estimator.predict_proba(test)
    assert p.index.equals(test.index)
    assert list(p.columns) == sorted(labels.unique())
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(estimator.predict_proba(test.iloc[[1]]), p.iloc[[1]], atol=1e-7)
    np.testing.assert_allclose(estimator.predict_proba(test.iloc[::-1]), p.iloc[::-1], atol=1e-7)
    probe = test.iloc[[1, 1, 0]].copy()
    probe.iloc[-1, 0] = 1000.0
    np.testing.assert_allclose(estimator.predict_proba(probe).iloc[:2], p.iloc[[1, 1]], atol=1e-7)
    restored = pickle.loads(pickle.dumps(estimator))
    np.testing.assert_array_equal(restored.predict(test), p.idxmax(axis=1))
    estimator.cleanup()


def test_registry_and_limits():
    info = get_system_registry()["AutoPrognosis"]
    assert info.system_cls is AutoPrognosisSystemModel
    (experiment,) = info.config_generator.generate_all_system_experiments(num_random_configs=0)
    assert experiment.model_constraints.regression_support is False
    X, y = load_iris(as_frame=True, return_X_y=True)
    with pytest.raises(TimeLimitExceeded):
        AutoPrognosisSystemModel(
            problem_type="multiclass",
            eval_metric=get_metric("log_loss"),
            fit_kwargs={"time_limit": 0.001},
        ).fit(X, y)
    with pytest.raises(ValueError, match="classification"):
        AutoPrognosisSystemModel(problem_type="regression", eval_metric=get_metric("rmse")).fit(X, y)


def test_worker_memory_limit():
    pytest.importorskip("autoprognosis")
    X, y = load_iris(as_frame=True, return_X_y=True)
    estimator = AutoPrognosisSystemModel(
        problem_type="multiclass",
        eval_metric=get_metric("log_loss"),
        fit_kwargs={"memory_limit": 0.001, "time_limit": 30},
    )
    with pytest.raises(MemoryError, match="memory budget"):
        estimator.fit(X, y)
    assert estimator._estimator is None
