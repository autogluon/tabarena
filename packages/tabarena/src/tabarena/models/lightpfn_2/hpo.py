from __future__ import annotations

from tabarena.models.lightpfn_2.model import LightPFN2Model
from tabarena.utils.config_utils import ConfigGenerator


def default_config() -> dict:
    """Encode and keep contexts in the refit model that serves repeated predictions."""
    return {"cache_context": False, "ag.refit_hyperparameters": {"cache_context": True}}


gen_lightpfn_2 = ConfigGenerator(model_cls=LightPFN2Model, search_space={}, manual_configs=[default_config()])
