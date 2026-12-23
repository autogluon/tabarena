from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("bin.tabm")

#: (problem type, config key, index) of the package's inference modules the engine runs in an inductive form.
INDUCTIVE_STAGES = (
    ("regression", "inference_idx_reg", 6),
    ("regression", "inference_idx_reg", 4),
    ("binary", "inference_idx_clf", 2),
    ("multiclass", "inference_idx_clf", 2),
)


def test_the_fallback_steps_cap_the_rows_as_tabm_does_and_keep_the_default_column_cap():
    from tabarena.method.registry import build, fallback_steps

    assert not build("TabM-A", 0).settings.parallel_folds, "every bag fits its folds one after the other"
    assert fallback_steps("TabM-A") == 3
    assert all("ag.keep_top_features" not in build("TabM-A", 0, fallback=step).hyperparameters for step in (1, 2, 3))
    tabm, own = build("TabM", 0).settings.fallbacks, build("TabM-A", 0).settings.fallbacks
    assert [{k: v for k, v in step.items() if k == "pipe.sampler"} for step in tabm[1:]] == [
        {k: v for k, v in step.items() if k == "pipe.sampler"} for step in own[1:]
    ]
    # every step fits one model on a holdout, the first without a row cap
    assert all(step["pipe.validation"]["id"] == "holdout" for step in own)
    assert "pipe.sampler" not in own[0]


@pytest.mark.parametrize(("problem_type", "key", "index"), INDUCTIVE_STAGES)
def test_a_prediction_does_not_change_with_the_rows_predicted_with_it(problem_type, key, index):
    from tabarena.models.agentic_tabm.model import AgenticTabMModel
    from tabarena.tools.audit_transduction import audit_transduction

    class TwoThreads(AgenticTabMModel):
        def fit(self, **kwargs):
            return super().fit(**{"num_cpus": 2, **kwargs})

    found = audit_transduction(TwoThreads, problem_type=problem_type, hyperparameters={"max_epochs": 3, key: index})
    assert found["failed"] == [], found["max_abs_diff"]


def test_the_variance_scale_is_the_median_over_training_rows():
    import torch

    from tabarena.models.agentic_tabm._internal.engine import variance_weighted

    rng = np.random.default_rng(0)
    heads = {"train": rng.normal(size=(64, 8)), "test": rng.normal(scale=3.0, size=(5, 8))}

    class Tensors:
        x_num = {part: torch.arange(len(values)).reshape(-1, 1) for part, values in heads.items()}
        x_cat = None
        y = {part: torch.zeros(len(values)) for part, values in heads.items()}

    class Data:
        preprocess_artifacts = {"target": {"inverse_transform": lambda values: values}}

    class Model:
        """Returns the stored heads of the rows it is called with; the training part is read first."""

        parts = iter(("train", "test"))

        def __call__(self, x_num, _x_cat):
            return torch.as_tensor(heads[next(self.parts)][x_num.reshape(-1).numpy()]).unsqueeze(-1)

    model = Model()
    rows = np.arange(0, 64, 2)
    out = variance_weighted(rows)(model, Tensors, Data, {"eval_batch_size": 1024}, None, ("test",))["test"]
    scale = np.median(heads["train"][rows].var(axis=1))
    alpha = np.exp(-heads["test"].var(axis=1) / (scale + 1e-12))
    expected = alpha * heads["test"].mean(axis=1) + (1 - alpha) * np.median(heads["test"], axis=1)
    np.testing.assert_allclose(out, expected.astype(np.float32), rtol=1e-5)
