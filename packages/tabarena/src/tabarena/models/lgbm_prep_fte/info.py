from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.models._model_info import ModelInfo
from tabarena.models.lgbm_prep_fte.hpo import gen_lgbm_prep_fte25, gen_lgbm_prep_fte200
from tabarena.models.lgbm_prep_fte.model import LGBMPrepFTE25Model, LGBMPrepModel

# A config-system: the portfolio replaces TabArena's random search, so the leaderboard shows only the tuned +
# ensembled result, as a system, while the per-config results are hosted like a model's.
# TODO(results): set `suite` / `date` / `verified` and add `cache_type` / `cache_kwargs` per the upload-method
# skill once the maintainers' run is hosted, then register both in the arenas' method collections.
_common_kwargs = dict(
    compute="cpu",
    date_introduced="2026-09",
    reference_url="https://github.com/atschalz/tabprep",
    organization="Yandex Research",
    license="Apache-2.0",
    commercial_use=True,
    verified=False,
)

#: TabArena-v0.1: the LightGBM default + the 200-config portfolio.
lgbm_prep_fte200_method_metadata = MethodMetadata.config_system(
    method="LightGBM-Prep-FTE200",
    name="LightGBM-Prep-FTE200",
    ag_key=LGBMPrepModel.ag_key,
    suite="tabarena-2026-11-20",
    date="2026-11-20",
    **_common_kwargs,
)

#: BeyondArena core2k: the LightGBM default + the first 25 configs of the same portfolio.
lgbm_prep_fte25_method_metadata = MethodMetadata.config_system(
    method="LightGBM-Prep-FTE25",
    name="LightGBM-Prep-FTE25",
    ag_key=LGBMPrepFTE25Model.ag_key,
    suite="beyondarena-2026-11-23",
    date="2026-11-23",
    **_common_kwargs,
)

# LightGBM comes with TabArena's AutoGluon install; TabPrep's generators are part of autogluon.features.
lgbm_prep_fte200_info = ModelInfo(
    model_cls=LGBMPrepModel,
    search_space=gen_lgbm_prep_fte200,
    method_metadata=lgbm_prep_fte200_method_metadata,
)
lgbm_prep_fte25_info = ModelInfo(
    model_cls=LGBMPrepFTE25Model,
    search_space=gen_lgbm_prep_fte25,
    method_metadata=lgbm_prep_fte25_method_metadata,
)
