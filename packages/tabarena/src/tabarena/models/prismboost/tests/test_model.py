"""Categorical encoding and the search space of the PrismBoost wrapper.

AutoGluon can hand over categoricals whose categories are integers. A level must be encoded the same
way whether or not the frame being transformed holds a missing value: pandas writes an integer
category as "2.0" in a column with a missing value and as "2" in one without, so a training fold with
missing values and a test fold without used to share no level, and every test level was unseen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("prismboost")

from tabarena.models.prismboost._internal.preprocessing import PrismBoostPreprocessor
from tabarena.models.prismboost.hpo import gen_prismboost

_CATEGORIES = [0, 1, 2, 3, 4]


def _frame(levels: list, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "level": pd.Categorical(levels, categories=_CATEGORIES),
            "x": rng.normal(size=len(levels)),
        }
    )


@pytest.mark.parametrize("encoder", ["onehot", "target"])
@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_level_encoding_ignores_missing_values_elsewhere(encoder: str, problem_type: str) -> None:
    rng = np.random.default_rng(0)
    levels = rng.choice(_CATEGORIES, size=200).astype(float)
    levels[::10] = np.nan
    train = _frame(list(levels))
    y = rng.integers(0, 2, 200) if problem_type == "binary" else rng.normal(size=200)
    # ohe_max_cardinality=1 sends the five-level column to the target encoder
    preprocessor = PrismBoostPreprocessor(
        problem_type=problem_type,
        numeric_scaler="standard",
        categorical_encoder=encoder,
        ohe_max_cardinality=32 if encoder == "onehot" else 1,
    )
    preprocessor.fit_transform(train, y)

    complete = _frame([2, 1, 4, 0, 3], seed=1)
    with_missing = _frame([2, 1, 4, 0, 3, np.nan], seed=1)
    np.testing.assert_allclose(preprocessor.transform(complete), preprocessor.transform(with_missing)[:5])
    if encoder == "onehot":
        # column 0 is the scaled "x"; every seen level sets exactly one of the level's indicators
        indicators = preprocessor.transform(complete)[:, 1:]
        assert np.isin(indicators, [0.0, 1.0]).all()
        assert np.all(indicators.sum(axis=1) == 1)


def test_search_space_keeps_the_default_round_cap() -> None:
    configs = gen_prismboost.generate_all_configs_lst(num_random_configs=25)
    assert len(configs) == 26
    assert all("n_estimators" not in config for config in configs)
