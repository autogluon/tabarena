from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata, ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.exaone_tabular.hpo import gen_exaone_tabular, gen_exaone_tabular_v15, gen_exaone_tabular_v15_fast
from tabarena.models.exaone_tabular.model import EXAONETabularModel
from tabarena.models.exaone_tabular.model_v15 import EXAONETabularV15FastModel, EXAONETabularV15Model

#: Intrinsic facts shared by every run of the model (the BeyondArena entries build on it).
exaone_tabular_descriptor = ModelDescriptor(
    display_name="EXAONE-Tabular",
    compute="gpu",
    is_bag=False,
    reference_url="https://github.com/LGAI-Research/EXAONE-Tabular",
    organization="LG AI Research",
    commercial_use=False,
    license="EXAONE AI Model License 1.2 - NC",
    date_introduced="2026-07-31",
)

# Superseded by the rerun below; kept so the hosted artifacts stay loadable.
exaone_tabular_method_metadata = MethodMetadata.config(
    method="EXAONE-Tabular",
    suite="tabarena-2026-08-06",
    ag_key="TA-EXAONE-TABULAR",
    config_default="EXAONE-Tabular_c1_default_BAG_L1",
    can_hpo=False,
    compute="gpu",
    is_bag=False,
    date="2026-08-06",
    date_introduced="2026-07-31",
    reference_url="https://github.com/LGAI-Research/EXAONE-Tabular",
    organization="LG AI Research",
    commercial_use=False,
    license="EXAONE AI Model License 1.2 - NC",
    display_name="EXAONE-Tabular",
    verified=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

# Rerun on the timing and warm-up pipeline (PR #584).
exaone_tabular_new_method_metadata = MethodMetadata.config(
    method="EXAONE-Tabular",
    validation_protocol="8x1",
    suite="tabarena-2026-09-16",
    ag_key="TA-EXAONE-TABULAR",
    config_default="EXAONE-Tabular_c1_default_BAG_L1",
    can_hpo=False,
    compute="gpu",
    is_bag=False,
    date="2026-09-16",
    date_introduced="2026-07-31",
    reference_url="https://github.com/LGAI-Research/EXAONE-Tabular",
    organization="LG AI Research",
    display_name="EXAONE-Tabular",
    verified=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
    commercial_use=False,
    license="EXAONE AI Model License 1.2 - NC",
)


exaone_tabular_info = ModelInfo(
    # The original weights and the v1.5 weights require incompatible versions of the package.
    superseded=True,
    model_cls=EXAONETabularModel,
    search_space=gen_exaone_tabular,
    method_metadata=exaone_tabular_new_method_metadata,
    pip_extra=(
        "exaonetabular @ git+https://github.com/LGAI-Research/EXAONE-Tabular.git@8638e07d09fad154249bd75ba4786181491f7025",
    ),
    prefetch_weights=EXAONETabularModel.prefetch_weights,
)

# The Base and Fast presets use the same inference package.
EXAONE_V15_PIP_EXTRA = (
    "exaonetabular[kernels] @ git+https://github.com/LGAI-Research/EXAONE-Tabular.git@57f147d46371719bf565f93e18dc8c61f441ae4f",
)

exaone_tabular_v15_descriptor = ModelDescriptor(
    display_name="EXAONE-Tabular-1.5",
    compute="gpu",
    is_bag=False,
    reference_url="https://github.com/LGAI-Research/EXAONE-Tabular",
    organization="LG AI Research",
    commercial_use=False,
    license="EXAONE AI Model License 1.2 - NC",
)

exaone_tabular_v15_method_metadata = exaone_tabular_v15_descriptor.method_metadata(
    method="EXAONE-Tabular-1.5",
    ag_key=EXAONETabularV15Model.ag_key,
    can_hpo=False,
    verified=False,
)

exaone_tabular_v15_info = ModelInfo(
    model_cls=EXAONETabularV15Model,
    search_space=gen_exaone_tabular_v15,
    method_metadata=exaone_tabular_v15_method_metadata,
    pip_extra=EXAONE_V15_PIP_EXTRA,
    prefetch_weights=EXAONETabularV15Model.prefetch_weights,
)

exaone_tabular_v15_fast_method_metadata = exaone_tabular_v15_descriptor.method_metadata(
    method="EXAONE-Tabular-1.5-Fast",
    display_name="EXAONE-Tabular-1.5-Fast",
    ag_key=EXAONETabularV15FastModel.ag_key,
    can_hpo=False,
    verified=False,
)

exaone_tabular_v15_fast_info = ModelInfo(
    model_cls=EXAONETabularV15FastModel,
    search_space=gen_exaone_tabular_v15_fast,
    method_metadata=exaone_tabular_v15_fast_method_metadata,
    pip_extra=EXAONE_V15_PIP_EXTRA,
    prefetch_weights=EXAONETabularV15FastModel.prefetch_weights,
)
