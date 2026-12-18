"""``classification_criterion`` of TabArena's forests: entropy by default on classification, both in the search."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabarena.models.extra_trees.hpo import gen_extratrees, generate_configs_xt
from tabarena.models.extra_trees.model import XTModel
from tabarena.models.random_forest.hpo import gen_randomforest, generate_configs_rf
from tabarena.models.random_forest.model import RFModel


@pytest.mark.parametrize(
    ("generator", "sample"), [(gen_randomforest, generate_configs_rf), (gen_extratrees, generate_configs_xt)]
)
def test_the_default_fits_classification_with_entropy_and_the_search_tries_both(generator, sample):
    assert generator.manual_configs[0]["classification_criterion"] == "entropy"
    assert {config["classification_criterion"] for config in sample(40)} == {"gini", "entropy"}


@pytest.mark.parametrize("model_cls", [RFModel, XTModel])
@pytest.mark.parametrize(
    ("problem_type", "labels", "criterion"),
    [("binary", 2, "entropy"), ("multiclass", 3, "entropy"), ("regression", None, "squared_error")],
)
def test_the_criterion_reaches_a_classifier_and_a_regressor_keeps_its_own(
    tmp_path, model_cls, problem_type, labels, criterion
):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60)})
    y = pd.Series(np.arange(60) % labels if labels else rng.normal(size=60))
    model = model_cls(
        path=str(tmp_path / "m"),
        name="forest",
        problem_type=problem_type,
        hyperparameters={"n_estimators": 4, "classification_criterion": "entropy"},
    )
    model.fit(X=X, y=y, num_cpus=1)
    assert model.model.criterion == criterion
