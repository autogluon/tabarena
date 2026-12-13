from __future__ import annotations

from tabarena.legacy.benchmark.validation_protocol import BEYONDARENA_VALIDATION_PROTOCOL
from tabarena.models._method_metadata import MethodMetadata
from tabarena.models._model_info import ModelInfo
from tabarena.models.lgbm_prep_fte.hpo import gen_lgbm_prep_fte25, gen_lgbm_prep_fte200
from tabarena.models.lgbm_prep_fte.model import LGBMPrepFTE25Model, LGBMPrepModel

# A config-system: the portfolio replaces TabArena's random search, so the leaderboard shows only the tuned +
# ensembled result, as a system, while the per-config results are hosted like a model's.
_common_kwargs = dict(
    compute="cpu",
    date_introduced="2026-09",
    reference_url="https://github.com/atschalz/tabprep",
    organization="Yandex Research",
    license="Apache-2.0",
    commercial_use=True,
    verified=False,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

#: TabArena-v0.1: the LightGBM default + the 200-config portfolio (`lgbmprepfte200_05122026` in BENCHMARK_LOG.md).
lgbm_prep_fte200_method_metadata = MethodMetadata.config_system(
    method="LightGBM-Prep-FTE200",
    name="LightGBM-Prep-FTE200",
    ag_key=LGBMPrepModel.ag_key,
    suite="tabarena-2026-12-05",
    date="2026-12-05",
    validation_protocol="8x1",
    **_common_kwargs,
)

#: BeyondArena core2k: the LightGBM default + the first 25 configs of the same portfolio
#: (`beyondarena_lgbmprepfte25_05122026` in BENCHMARK_LOG.md). A recorded divergence from the standard 16 vCPU / 64 GB
#: node: the 105 items one fold of which does not fit in 64 GB (the TabPrep configs on the 1M-row tables, the log entry
#: lists them) ran on 32 vCPU / 256 GB nodes, with the fit still capped at 16 CPUs and the 4 h limit.
lgbm_prep_fte25_method_metadata = MethodMetadata.config_system(
    method="LightGBM-Prep-FTE25",
    name="LightGBM-Prep-FTE25",
    ag_key=LGBMPrepFTE25Model.ag_key,
    suite="beyondarena-2026-12-05",
    date="2026-12-05",
    validation_protocol=BEYONDARENA_VALIDATION_PROTOCOL.key(),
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
