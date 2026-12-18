from __future__ import annotations

from tabarena.systems.hyperbox.system import HyperboxSystemModel
from tabarena.utils.config_utils import SystemConfigGenerator

gen_hyperbox = SystemConfigGenerator(
    model_cls=HyperboxSystemModel,
    name="Hyperbox",
    manual_configs=[
        {"mode": "standard"},
        {"mode": "fast"},
        {"mode": "best"},
    ],
)
