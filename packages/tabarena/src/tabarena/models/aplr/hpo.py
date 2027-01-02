from __future__ import annotations

from autogluon.common.space import Real

from tabarena.models.aplr.model import APLRModel
from tabarena.utils.config_utils import ConfigGenerator

gen_aplr = ConfigGenerator(
    model_cls=APLRModel,
    manual_configs=[{}],
    search_space={
        "spline_degrees_of_freedom": Real(3, 6),
        "interaction_degrees_of_freedom_multiplier": Real(1, 2),
        "penalty_for_interactions": Real(0, 1),
    },
)
