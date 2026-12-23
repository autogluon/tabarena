"""A prediction batch holds at most ``AgenticTabMImplementation.eval_cells`` cells, and a row's prediction does not
depend on the batch it is in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("bin.tabm")

HP = {"max_epochs": 2, "k": 4, "d_block": 32, "n_bins": 8}


def _fit(tmp_path, name: str, X: pd.DataFrame, y: pd.Series):
    from tabarena.models.agentic_tabm.model import AgenticTabMModel

    model = AgenticTabMModel(path=str(tmp_path), name=name, problem_type="regression", hyperparameters=HP)
    model.fit(X=X.iloc[:600], y=y.iloc[:600], X_val=X.iloc[600:800], y_val=y.iloc[600:800], num_gpus=0, num_cpus=2)
    return model


def test_the_rows_of_a_prediction_batch_shrink_with_the_columns():
    from tabarena.models.agentic_tabm._internal.engine import AgenticTabMImplementation

    class Shape:
        def __init__(self, num: int, cat: int):
            self.n_num_features, self.cat_cardinalities = num, [3] * cat

    engine = AgenticTabMImplementation.__new__(AgenticTabMImplementation)
    engine.trial_params_ = {"eval_batch_size": 32768}
    assert engine._eval_rows(Shape(4, 0)) == 32768, "a narrow table keeps the config's batch"
    assert engine._eval_rows(Shape(160, 4)) == (1 << 18) // 164
    assert engine._eval_rows(Shape(5000, 0)) == 256, "at least 256 rows"


def test_a_prediction_does_not_depend_on_the_rows_of_its_batch(tmp_path, monkeypatch):
    from tabarena.models.agentic_tabm._internal.engine import AgenticTabMImplementation

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(1400, 4)).astype("float32"), columns=list("abcd"))
    y = pd.Series(X["a"] - 2 * X["c"])
    whole = _fit(tmp_path / "whole", "whole", X, y)
    monkeypatch.setattr(AgenticTabMImplementation, "eval_cells", 1024)  # 256 rows a batch
    split = _fit(tmp_path / "split", "split", X, y)
    assert split.model.trial_params_["eval_batch_size"] == 256
    assert whole.model.trial_params_["eval_batch_size"] == 32768
    np.testing.assert_allclose(split.predict(X.iloc[800:]), whole.predict(X.iloc[800:]), rtol=1e-5, atol=1e-6)
