from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabarena.tools.audit_model import ModelUnderAudit, audit_model
from tabarena.tools.audit_system import FAIL, PASS, make_synthetic_split

pytest.importorskip("sklearn")
pytest.importorskip("autogluon.tabular")

from autogluon.core.models import AbstractModel


@pytest.fixture(autouse=True)
def _few_threads():
    from threadpoolctl import threadpool_limits

    with threadpool_limits(4):
        yield


class _HonestModel(AbstractModel):
    """Gradient boosting on the training rows, each test row predicted on its own."""

    def _fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        cls = HistGradientBoostingRegressor if self.problem_type == "regression" else HistGradientBoostingClassifier
        self.model = cls(max_iter=50, random_state=0).fit(self._numeric(X), y)

    @staticmethod
    def _numeric(X: pd.DataFrame) -> np.ndarray:
        return X.apply(lambda c: c.cat.codes if isinstance(c.dtype, pd.CategoricalDtype) else c).to_numpy(float)

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        X = self._numeric(self.preprocess(X, **kwargs))
        if self.problem_type == "regression":
            return self.model.predict(X)
        proba = self.model.predict_proba(X)
        return proba[:, 1] if self.problem_type == "binary" else proba


class _TransductiveModel(_HonestModel):
    """Shifts every prediction by the mean of the batch it is handed."""

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        proba = super()._predict_proba(X, **kwargs)
        shift = float(np.nanmean(self._numeric(self.preprocess(X, **kwargs))))
        return np.clip(proba + 0.05 * np.tanh(shift), 0, 1)


def _split(problem_type: str):
    return make_synthetic_split(problem_type, seed=0, n_samples=600)


def test_an_honest_model_passes_the_api_probes():
    results = audit_model(
        _HonestModel,
        datasets=[_split("binary"), _split("regression")],
        checks=("transduction", "labels", "shuffled", "jitter", "time"),
        time_limit=60,
    )
    assert not [r for r in results if r.verdict == FAIL]
    assert all(r.verdict == PASS for r in results if r.check in ("transduction", "labels"))


def test_a_transductive_model_fails():
    results = audit_model(_TransductiveModel, datasets=[_split("binary")], checks=("transduction",), time_limit=60)
    (check,) = [r for r in results if r.check == "transduction"]
    assert check.verdict == FAIL


def test_predictions_come_back_in_the_original_label_space():
    data = _split("multiclass")
    sut = ModelUnderAudit(system_cls=_HonestModel, time_limit=60)
    try:
        _, pred = sut.fit_predict(data, data.X_train, data.y_train, data.X_test, probe="base")
    finally:
        sut.cleanup()
    assert sorted(map(str, pred.columns)) == sorted({str(v) for v in data.y_train})
    assert np.allclose(pred.sum(axis=1), 1.0)
    assert {"fit_s", "predict_s"} <= set(sut.calls[-1])
