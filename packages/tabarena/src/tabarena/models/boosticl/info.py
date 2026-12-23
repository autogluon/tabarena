from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.boosticl.hpo import gen_boosticl
from tabarena.models.boosticl.model import BoostICLModel

#: Keep in sync with packages/tabarena/pyproject.toml. The package ships its 1.6 MB checkpoint, so there
#: is nothing to prefetch.
_PIP_EXTRA = ("boosticl @ git+https://github.com/Ofirlin/BoostICL@bbb6912e14027a5320ffb9bcfcaee63a84abac5a",)

boosticl_descriptor = ModelDescriptor(
    display_name="BoostICL",
    compute="gpu",
    is_bag=False,
    reference_url="https://github.com/Ofirlin/BoostICL",
    license="Apache-2.0",
    commercial_use=True,
    organization="Bar-Ilan University",
    date_introduced="2026-12-17",
)

boosticl_method_metadata = boosticl_descriptor.method_metadata(
    method="BoostICL",
    ag_key=BoostICLModel.ag_key,
    model_key="BOOSTICL",
    config_default="BoostICL_c1_default_BAG_L1",
    can_hpo=False,
    date="2026-12-23",
    validation_protocol="8x1",
    suite="tabarena-2026-12-23",
    verified=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

boosticl_info = ModelInfo(
    model_cls=BoostICLModel,
    search_space=gen_boosticl,
    method_metadata=boosticl_method_metadata,
    pip_extra=_PIP_EXTRA,
)
