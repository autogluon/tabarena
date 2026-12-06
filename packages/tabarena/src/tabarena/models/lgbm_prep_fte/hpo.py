from __future__ import annotations

import json
from pathlib import Path

from tabarena.models.lgbm_prep_fte.model import LGBMPrepFTE25Model, LGBMPrepModel
from tabarena.utils.config_utils import ConfigGenerator

CONFIGS_PATH = Path(__file__).with_name("configs.json")
#: How many configs of the portfolio each arena runs: the LightGBM default plus the first 200 or 25 selected.
N_CONFIGS = {"tabarena": 201, "beyondarena": 26}


def load_configs(arena: str = "tabarena") -> list[dict]:
    """The arena's configs in selection order; the first is the LightGBM default (no TabPrep, no parameters)."""
    return json.loads(CONFIGS_PATH.read_text())["configs"][: N_CONFIGS[arena]]


# A fixed portfolio, not a search space: there are no random configs, and every config is a manual one.
gen_lgbm_prep_fte200 = ConfigGenerator(
    model_cls=LGBMPrepModel, search_space={}, manual_configs=load_configs("tabarena")
)
gen_lgbm_prep_fte25 = ConfigGenerator(
    model_cls=LGBMPrepFTE25Model, search_space={}, manual_configs=load_configs("beyondarena")
)
