# SPDX-License-Identifier: MIT
from __future__ import annotations

from tabarena.systems.refineicl2.system import RefineICLSystem
from tabarena.utils.config_utils import SystemConfigGenerator


def _config(name: str, entry: str) -> SystemConfigGenerator:
    return SystemConfigGenerator(model_cls=RefineICLSystem, name=name, manual_configs=[{"entry": entry}])


gen_tcs = _config("RefineICL2-SplitC", "tcs")
gen_trs = _config("RefineICL2-DualR", "trs")
gen_bcs = _config("RefineICL2-Routes2", "bcs")
gen_brs = _config("RefineICL2-SplitR", "brs")
