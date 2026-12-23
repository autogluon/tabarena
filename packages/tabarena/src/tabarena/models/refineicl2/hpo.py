# SPDX-License-Identifier: MIT
from __future__ import annotations

from tabarena.models.refineicl2.model import RefineICLModel
from tabarena.utils.config_utils import ConfigGenerator

gen_refineicl2 = ConfigGenerator(model_cls=RefineICLModel, manual_configs=[{}], search_space={})
