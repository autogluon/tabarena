# SPDX-License-Identifier: MIT
from __future__ import annotations

from tabarena.systems.refineicl2.system import RefineICLSystem
from tabarena.utils.config_utils import SystemConfigGenerator

gen_refineicl2 = SystemConfigGenerator(model_cls=RefineICLSystem, name="RefineICL2-thinking", manual_configs=[{}])
