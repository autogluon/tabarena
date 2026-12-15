"""The KV cache of Kumo-Tabular: the code tasks of ``ECOC``, the bytes per row and member, the fallback steps."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tabarena.models.kumo_tabular.model import cache_bytes, context_rows_within, ecoc_tasks

#: (code tasks, bytes per row, bytes per member) of each size at 76 columns, float16, as `cache_bytes_of` counts them.
LARGE = (12_288, 786_432 * 152)
SMALL = (24_576, 131_072 * 152)


def test_ecoc_runs_code_tasks_above_ten_classes():
    assert [ecoc_tasks(k) for k in (None, 0, 2, 10, 11, 30, 101)] == [1, 1, 1, 1, 8, 8, 12]


@pytest.mark.parametrize(("name", "members", "per_row", "per_member"), [("large", 16, *LARGE), ("small", 8, *SMALL)])
def test_force_2020_is_capped_by_both_steps_and_a_native_fit_is_not(name, members, per_row, per_member):
    # force_2020: 973,462 rows, 76 columns, 11 classes; the host ran out of memory at every step of the cell cap.
    cache = (ecoc_tasks(11), per_row, per_member)
    assert cache_bytes(973_462, members, 200_000, *cache) > 160e9, name
    assert context_rows_within(973_462, 76, members, 200_000, None, None, cache) == 200_000
    for cells, budget in ((3.3e9, 64e9), (1.6e9, 32e9)):
        rows = context_rows_within(973_462, 76, members, 200_000, cells, budget, cache)
        assert 1024 <= rows < 200_000 and cache_bytes(973_462, members, rows, *cache) <= budget, name


def test_the_largest_caches_that_passed_natively_stay_within_the_first_step():
    # maps_router_eta_1m on the large model: regression, 200k rows per member, 997 columns (the member term counts 500).
    cache = (ecoc_tasks(None), 12_288, 786_432 * 500)
    assert cache_bytes(1_000_000, 16, 200_000, *cache) == pytest.approx(45.6e9, rel=0.01)
    assert context_rows_within(1_000_000, 997, 16, 200_000, 3.3e9, 64e9, cache) == 200_000
    # micro_mass on the large model: 382 rows, 1,082 columns, 20 classes, the largest cache among the passed items.
    cache = (ecoc_tasks(20), 12_288, 786_432 * 500)
    assert cache_bytes(382, 16, 200_000, *cache) == pytest.approx(50.9e9, rel=0.01)
    assert context_rows_within(382, 1_082, 16, 200_000, 3.3e9, 64e9, cache) == 200_000


def test_every_fallback_step_sets_a_cache_cap():
    from tabarena.method.settings import class_settings, fallback_config
    from tabarena.models.kumo_tabular.model import (
        KumoTabularMediumModel,
        KumoTabularModel,
        KumoTabularSmallModel,
    )

    config = {"cache_context": False, "ag.refit_hyperparameters": {"cache_context": True}}
    for cls in (KumoTabularModel, KumoTabularMediumModel, KumoTabularSmallModel):
        settings = class_settings(cls)
        assert fallback_config(settings, config, 0) == config
        first = 1 if cls is KumoTabularModel else 2
        assert [fallback_config(settings, config, level)["max_cache_bytes"] for level in (first, first + 1)] == [
            64e9,
            32e9,
        ]
    for cls in (KumoTabularMediumModel, KumoTabularSmallModel):
        # The model fitted on all rows takes the refit hyperparameters, so the step turns its cache off there too.
        uncached = fallback_config(class_settings(cls), config, 1)
        assert uncached["ag.refit_hyperparameters"] == {"cache_context": False} and "max_cache_bytes" not in uncached


def test_the_counted_bytes_per_row_are_the_cache_a_fit_keeps(tmp_path):
    """The slope of the kept cache over the context rows, on the CPU in float32: twice the float16 count."""
    pytest.importorskip("sdm")
    import numpy as np
    import pandas as pd

    from tabarena.models.kumo_tabular import _estimators
    from tabarena.models.kumo_tabular.model import KumoTabularSmallModel, cache_bytes_of

    network = _estimators.load_network(task="classification", size="small", device=torch.device("cpu"))
    per_row, per_member = cache_bytes_of(network, 76)
    assert (per_row, per_member) == SMALL
    rng = np.random.default_rng(0)
    sizes = {}
    for rows in (64, 128):
        X = pd.DataFrame(rng.normal(size=(rows, 4)), columns=list("abcd"))
        y = pd.Series(np.arange(rows) % 11)
        model = KumoTabularSmallModel(
            path=str(tmp_path / str(rows)), name="m", problem_type="multiclass", hyperparameters={"num_estimators": 1}
        )
        model.fit(X=X, y=y, num_gpus=0)
        sizes[rows] = model.model.cache.size()
    assert (sizes[128] - sizes[64]) / 64 == 2 * ecoc_tasks(11) * per_row
