from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("neuralk_oss")


def _many_classes(n: int = 400, classes: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    y = pd.Series(np.digitize(X["f0"] + 0.3 * X["f1"], np.quantile(X["f0"], np.linspace(0, 1, classes + 1)[1:-1])))
    return X, y


def _proba(tmp_path, name: str, *, split: bool, monkeypatch) -> np.ndarray:
    from sdm.models import ecoc

    from tabarena.models.seldon import model as seldon

    monkeypatch.setattr(seldon, "ECOC_TASK_CELLS", -1 if split else 10**12)
    X, y = _many_classes()
    model = seldon.SeldonMiniModel(
        path=str(tmp_path / name), name="m", problem_type="multiclass", eval_metric="log_loss"
    )
    model.fit(X=X, y=y, num_gpus=0)
    assert getattr(ecoc.ECOC.forward, "_tabarena_split", False)
    return model.predict_proba(_many_classes(seed=1)[0])


def test_code_tasks_one_per_pass_score_as_all_at_once(tmp_path, monkeypatch):
    """A table above the head's 10 classes: the split code tasks give the library's scores, cached and replayed."""
    together = _proba(tmp_path, "together", split=False, monkeypatch=monkeypatch)
    apart = _proba(tmp_path, "apart", split=True, monkeypatch=monkeypatch)
    assert together.shape == (400, 12)
    np.testing.assert_allclose(apart, together, atol=1e-5)
