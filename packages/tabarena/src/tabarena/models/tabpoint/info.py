from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.tabpoint.hpo import gen_tabpoint
from tabarena.models.tabpoint.model import TabPOINTModel

#: Keep in sync with the `tabpoint` extra in pyproject.toml. The package is installed from its repository at a pinned
#: commit. FlashAttention-4, the attention kernel of the run (a pre-release on PyPI), is pinned to the tested release.
_PIP_EXTRA = (
    "tabpoint[fast] @ git+https://github.com/rgklab/tabpoint.git@b87224473b23680e8d56b12f234d53c41506d2e5",
    "flash-attn-4==4.0.0b44",
)

#: The weights are CC BY-NC 4.0 (non-commercial); the package is under the PolyForm Noncommercial License 1.0.0.
tabpoint_descriptor = ModelDescriptor(
    display_name="TabPOINT",
    compute="gpu",
    is_bag=False,
    reference_url="https://github.com/rgklab/tabpoint",
    organization="UofT RGK Lab",
    license="CC-BY-NC-4.0",
    commercial_use=False,
    date_introduced="2026-12-21",
)

tabpoint_method_metadata = tabpoint_descriptor.method_metadata(
    method="TabPOINT",
    ag_key=TabPOINTModel.ag_key,
    config_default="TabPOINT_c1_default_BAG_L1",
    can_hpo=False,
    date="2026-12-22",
    verified=True,
    cache_type="r2",
    validation_protocol="8x1",
    suite="tabarena-2026-12-22",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

tabpoint_info = ModelInfo(
    model_cls=TabPOINTModel,
    search_space=gen_tabpoint,
    method_metadata=tabpoint_method_metadata,
    pip_extra=_PIP_EXTRA,
    prefetch_weights=TabPOINTModel.prefetch_weights,
)
