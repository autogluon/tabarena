# SPDX-License-Identifier: MIT
from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.models._model_info import ModelInfo
from tabarena.models.refineicl2.hpo import gen_refineicl2
from tabarena.models.refineicl2.model import RefineICLModel, prefetch_weights

# Run refineiclv2_23122026: refineicl 2.0.0rc3 (HF commit 4794be33), which keeps the fitted context cache through
# saving; the predictions equal those of the first run (refineiclv2_22122026, refineicl 003bdf68).
refineicl2_method_metadata = MethodMetadata.config(
    method="RefineICLV2",
    compute="gpu",
    ag_key="REFINEICLV2",
    config_default="RefineICLV2_c1_default_BAG_L1",
    display_name="RefineICLV2",
    organization="inclusionAI",
    reference_url="https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2",
    license="MITNC-1.0",
    can_hpo=False,
    is_bag=False,
    commercial_use=False,
    date="2026-12-23",
    validation_protocol="8x1",
    suite="tabarena-2026-12-23",
    verified=True,
    has_results=True,
    has_processed=True,
    has_raw=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

refineicl2_info = ModelInfo(
    model_cls=RefineICLModel,
    search_space=gen_refineicl2,
    method_metadata=refineicl2_method_metadata,
    prefetch_weights=prefetch_weights,
    pip_extra=(
        "refineicl @ git+https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2@4794be330fa7b2c8b76c6100ffdc87688f8af3f2",
    ),
)
