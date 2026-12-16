from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabarena.models.extra_trees.hpo import generate_configs_xt
from tabarena.models.extra_trees.model import XTModel
from tabarena.models.random_forest.hpo import generate_configs_rf
from tabarena.models.random_forest.model import RFModel


@pytest.mark.parametrize("generate_configs", [generate_configs_rf, generate_configs_xt])
def test_forest_search_samples_both_classification_criteria(generate_configs):
    configs = generate_configs(25)
    assert {config["classification_criterion"] for config in configs} == {"gini", "entropy"}
    assert configs == generate_configs(25)


@pytest.mark.parametrize("model_class", [RFModel, XTModel])
@pytest.mark.parametrize(
    ("problem_type", "num_classes", "criterion"),
    [("binary", 2, "entropy"), ("multiclass", 3, "entropy"), ("regression", None, "squared_error")],
)
def test_classification_criterion_only_applies_to_classifiers(
    model_class, problem_type, num_classes, criterion, tmp_path
):
    x = pd.DataFrame({"value": np.arange(30, dtype=float)})
    y = pd.Series(np.arange(len(x)))
    if num_classes is not None:
        y %= num_classes
    model = model_class(
        path=str(tmp_path),
        problem_type=problem_type,
        hyperparameters={"n_estimators": 5, "random_state": 0, "classification_criterion": "entropy"},
    )
    model.fit(X=x, y=y, num_cpus=1)
    assert model.model.criterion == criterion
