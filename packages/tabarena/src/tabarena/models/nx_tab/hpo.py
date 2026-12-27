from __future__ import annotations

from tabarena.models.kumo_tabular.hpo import default_config
from tabarena.models.nx_tab.model import NXTabModel
from tabarena.utils.config_utils import ConfigGenerator

gen_nx_tab = ConfigGenerator(
    model_cls=NXTabModel,
    search_space={},
    manual_configs=[default_config()],
)
