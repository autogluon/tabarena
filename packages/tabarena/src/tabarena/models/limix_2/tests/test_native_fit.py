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


def test_a_native_fit_under_the_cell_cap_is_untouched(tmp_path, stub_fit):
    model, built = stub_fit(tmp_path, shape=(120_000, 12))
    assert model._X_train.shape == (120_000, 12)
    assert len(built["inference_config"]["pipelines"]) == 32
    assert "test_batch_size" not in built["hps"]  # the library's own query batching


def test_a_narrow_table_takes_larger_batches_within_the_forward_cells():
    from tabarena.models.limix_2.model import (
        LIMIX2_FORWARD_CELLS,
        LIMIX2_MAX_TEST_BATCH_SIZE,
        LIMIX2_TEST_BATCH_SIZE,
        limix2_test_batch,
    )

    assert limix2_test_batch(20_000, 24) == LIMIX2_MAX_TEST_BATCH_SIZE
    assert limix2_test_batch(20_000, 108) == LIMIX2_FORWARD_CELLS // 108 - 20_000
    assert limix2_test_batch(20_000, 200) == LIMIX2_TEST_BATCH_SIZE  # no room: the smallest batch


def test_a_fallback_step_takes_its_table_and_members_as_given(tmp_path, stub_fit):
    """In a step the sampler and the column cap shaped the table; the cap of a first attempt does not cut it again."""
    from tabarena.method.settings import class_settings, fallback_config
    from tabarena.models.limix_2.model import LimiX2Model, limix2_test_batch

    step = fallback_config(class_settings(LimiX2Model), {}, 1)
    hyperparameters = {k: v for k, v in step.items() if not k.startswith("pipe.") and k != "ag.max_batch_size"}
    model, built = stub_fit(tmp_path, shape=(40_000, 300), **hyperparameters)
    assert model._X_train.shape == (40_000, 200)  # 200 columns of the highest F-score, every row given
    assert len(model._kept_features) == 200
    assert len(built["inference_config"]["pipelines"]) == 16
    assert built["hps"]["test_batch_mode"] == "fixed"
    assert built["hps"]["test_batch_size"] == limix2_test_batch(40_000, 200)


def test_the_steps_draw_fewer_rows_columns_and_members():
    from tabarena.method.settings import class_settings, fallback_config
    from tabarena.models._fallbacks import MAX_COLS
    from tabarena.models.limix_2.model import LimiX2Model

    settings = class_settings(LimiX2Model)
    assert fallback_config(settings, {}, 0) == {}
    steps = [fallback_config(settings, {}, level) for level in (1, 2)]
    sampled = [step["pipe.sampler"]["params"] for step in steps]
    assert [(p["max_rows"], p["max_cells"], p["min_rows"]) for p in sampled] == [
        (20_000, 2_000_000, 5_000),
        (10_000, 1_000_000, 2_500),
    ]
    assert [(step[MAX_COLS], step["max_members"]) for step in steps] == [(200, 16), (100, 8)]
    assert all(step["max_cells"] is None and step["ag.max_batch_size"] == 100_000 for step in steps)
