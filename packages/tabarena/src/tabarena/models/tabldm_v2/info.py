from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.tabldm_v2.hpo import gen_tabldm_v2
from tabarena.models.tabldm_v2.model import TabLDMv2Model

#: Keep in sync with the `tabldm_v2` extra in pyproject.toml.
_PIP_EXTRA = (
    "Xiaomi-TabLDM @ git+https://github.com/xiaomi-research/xiaomi-tabldm.git@544706e57aa051548304a3aa89db5b0b47653796",
)

tabldm_v2_descriptor = ModelDescriptor(
    display_name="Xiaomi-TabLDM-2",
    compute="gpu",
    is_bag=False,
    reference_url="https://huggingface.co/occams/Xiaomi-TabLDM",
    organization="Xiaomi",
    license="Apache-2.0",
    date_introduced="2026-12-17",
)

# Not benchmarked yet: no hosted artifacts, so the registry entry is all that exists.
tabldm_v2_method_metadata = tabldm_v2_descriptor.method_metadata(
    method="Xiaomi-TabLDM-2",
    ag_key="TA-XIAOMI-TABLDM-2",
    model_key="XIAOMI-TABLDM-2",
    config_default="Xiaomi-TabLDM-2_c1_default_BAG_L1",
    can_hpo=False,
    date="2026-12-17",
    validation_protocol="8x1",
    verified=False,
    has_raw=False,
    has_processed=False,
    has_results=False,
)

tabldm_v2_info = ModelInfo(
    model_cls=TabLDMv2Model,
    search_space=gen_tabldm_v2,
    method_metadata=tabldm_v2_method_metadata,
    # Not on PyPI; pinned to a fixed commit. Keep in sync with the `tabldm_v2` extra in
    # pyproject.toml.
    pip_extra=_PIP_EXTRA,
    prefetch_weights=TabLDMv2Model.prefetch_weights,
)
