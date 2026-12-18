from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("limix")


@pytest.fixture
def stub_fit(monkeypatch):
    """A LimiX-2 fit that stops where the predictor is built and records what it is given."""
    from tabarena.models.limix_2 import model as limix_model

    built = {}

    def build(**kwargs):
        built.update(kwargs)
        return object()

    monkeypatch.setattr(limix_model, "_build_limix2_predictor", build)
    monkeypatch.setattr(limix_model.LimiX2Model, "prefetch_weights", classmethod(lambda cls: "unused.ckpt"))
    monkeypatch.setattr(limix_model.LimiX2Model, "_resolve_fit_device", lambda self, num_gpus: "cpu")
    monkeypatch.setattr(limix_model.LimiX2Model, "predict_limit_s", 600, raising=False)

    def fit(tmp_path, shape=(40_000, 300), **hyperparameters):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=shape).astype("float32"), columns=[f"c{i}" for i in range(shape[1])])
        y = pd.Series(X["c3"].to_numpy() + rng.normal(size=len(X)))
        model = limix_model.LimiX2Model(
            path=str(tmp_path), name="m", problem_type="regression", hyperparameters=hyperparameters
        )
        model.fit(X=X, y=y)
        return model, built

    return fit


def test_a_native_fit_takes_the_caps_alone(tmp_path, stub_fit):
    from tabarena.models.limix_2.model import LIMIX2_MAX_ROWS, LIMIX2_TEST_BATCH_SIZE

    model, built = stub_fit(tmp_path)
    assert model._X_train.shape == (LIMIX2_MAX_ROWS, 300)
    assert len(built["inference_config"]["pipelines"]) == 32
    assert built["hps"]["test_batch_size"] == LIMIX2_TEST_BATCH_SIZE
    assert model._query_batch is None  # the query rows go to the predictor in one call


def test_the_first_fallback_step_sizes_the_predict(tmp_path, stub_fit):
    from tabarena.models.limix_2.model import limix2_predict_seconds, limix2_test_batch

    model, built = stub_fit(tmp_path, plan_predict=True)
    members = len(built["inference_config"]["pipelines"])
    rows, cols = model._X_train.shape
    assert members < 32
    assert built["hps"]["test_batch_size"] == model._query_batch == limix2_test_batch(rows, cols)
    assert limix2_predict_seconds(20_000, rows, cols, members=members, task_type="Regression") <= 0.75 * 600


def test_a_native_fit_under_the_cell_cap_is_untouched(tmp_path, stub_fit):
    model, built = stub_fit(tmp_path, shape=(120_000, 12))
    assert model._X_train.shape == (120_000, 12)
    assert len(built["inference_config"]["pipelines"]) == 32
    assert "test_batch_size" not in built["hps"]  # the library's own query batching
    assert model._query_batch is None


def test_a_fallback_step_sizes_a_table_under_the_cell_cap(tmp_path, stub_fit):
    """A narrow table with many rows carries every row into each forward pass: the plan sizes it too, within the
    training-row ceiling the cost model holds under.
    """
    from tabarena.models.limix_2.model import (
        LIMIX2_FORWARD_CELLS,
        LIMIX2_MAX_ROWS,
        limix2_predict_seconds,
        limix2_test_batch,
    )

    model, built = stub_fit(tmp_path, shape=(120_000, 12), plan_predict=True)
    members = len(built["inference_config"]["pipelines"])
    rows, cols = model._X_train.shape
    assert (rows, cols) == (LIMIX2_MAX_ROWS, 12)
    assert built["hps"]["test_batch_size"] == model._query_batch == limix2_test_batch(rows, cols)
    assert (rows + model._query_batch) * cols <= LIMIX2_FORWARD_CELLS
    assert limix2_predict_seconds(60_000, rows, cols, members=members, task_type="Regression") <= 0.75 * 600


def test_a_fallback_step_keeps_at_most_its_members(tmp_path, stub_fit):
    """The member cap holds whatever the cost model says: a wide table that filled the card was off by over 2x."""
    model, built = stub_fit(tmp_path, shape=(5_000, 20), plan_predict=True, max_members=16)
    assert len(built["inference_config"]["pipelines"]) == 16
    assert model._X_train.shape == (5_000, 20)
    model, built = stub_fit(tmp_path, max_members=16)  # a native fit takes no step
    assert len(built["inference_config"]["pipelines"]) == 32
