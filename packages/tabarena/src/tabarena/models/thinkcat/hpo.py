from __future__ import annotations

from tabarena.models.thinkcat.model import ThinkcatSmallModel
from tabarena.utils.config_utils import ConfigGenerator


def default_config() -> dict:
    """Default config: enable the context KV cache only on the refit model.

    Bagged fold models predict out-of-fold rows once and are then discarded (``refit_folds=True``),
    so disabling the persistent KV cache during fold fits reduces host RAM while keeping identical
    predictions; the refit model turns ``use_kv_cache=True`` back on for test queries.
    """
    return {"use_kv_cache": False, "ag.refit_hyperparameters": {"use_kv_cache": True}}


gen_thinkcat_small = ConfigGenerator(
    model_cls=ThinkcatSmallModel,
    search_space={},
    manual_configs=[default_config()],
)
