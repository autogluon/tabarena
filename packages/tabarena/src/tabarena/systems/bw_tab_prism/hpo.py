from __future__ import annotations

from tabarena.systems.bw_tab_prism.system import BWTabPrismSystemModel
from tabarena.utils.config_utils import SystemConfigGenerator

gen_bw_tab_prism = SystemConfigGenerator(
    model_cls=BWTabPrismSystemModel,
    name="BW-TAB-PRISM",
    manual_configs=[
        {"preset": "gpu_fm", "n_folds": 5, "use_foundation_models": True, "n_fm_estimators": 8, "use_bf16": True},
    ],
)
