from __future__ import annotations

from tabarena.models.lattice_1_1.model import Lattice11Model, Lattice11TinyModel
from tabarena.utils.config_utils import ConfigGenerator


def default_config() -> dict:
    """Cache the training context for the refit model only."""
    return {"kv_cache": False, "ag.refit_hyperparameters": {"kv_cache": True, "kv_cache_device": "cpu"}}


gen_lattice11 = ConfigGenerator(model_cls=Lattice11Model, search_space={}, manual_configs=[default_config()])
gen_lattice11_tiny = ConfigGenerator(
    model_cls=Lattice11TinyModel,
    search_space={},
    manual_configs=[{**default_config(), "n_estimators": Lattice11TinyModel.default_n_estimators}],
)
