from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")


def test_the_fallback_steps_fit_the_folds_in_sequence_then_cap_the_columns_and_the_rows():
    from tabarena.method.registry import build, fallback_steps

    assert build("LightGBM", 0).hyperparameters == {}
    assert build("LightGBM", 0).settings.parallel_folds
    assert fallback_steps("LightGBM") == 3
    assert build("LightGBM", 0, fallback=1).hyperparameters == {"ag.keep_top_features": 50_000}
    assert not build("LightGBM", 0, fallback=1).settings.parallel_folds
    assert build("LightGBM", 0, fallback=2).hyperparameters == {"ag.keep_top_features": 25_000}  # and fewer rows


def test_a_capped_fit_keeps_the_columns_of_the_highest_f_score(tmp_path):
    from tabarena.models.lightgbm.model import LGBModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 60)), columns=[f"c{i}" for i in range(60)])
    y = X["c7"] + 0.5 * X["c41"] + 0.1 * rng.normal(size=300)
    model = LGBModel(
        path=str(tmp_path),
        name="m",
        problem_type="regression",
        hyperparameters={"num_boost_round": 20, "ag.keep_top_features": 10},
    )
    model.fit(X=X, y=y)
    assert len(model._kept_features) == 10 and {"c7", "c41"} <= set(model._kept_features)
    assert model.predict(X).shape == (300,)
