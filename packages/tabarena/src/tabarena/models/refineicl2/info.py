# SPDX-License-Identifier: MIT
from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.models._model_info import ModelInfo
from tabarena.models.refineicl2.hpo import gen_refineicl2
from tabarena.models.refineicl2.model import RefineICLModel, prefetch_weights

refineicl2_info = ModelInfo(
    model_cls=RefineICLModel,
    search_space=gen_refineicl2,
    method_metadata=MethodMetadata.config(
        method="RefineICLV2",
        compute="gpu",
        ag_key="REFINEICLV2",
        display_name="RefineICLV2",
        organization="inclusionAI",
        reference_url="https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2",
        license="MITNC-1.0",
        can_hpo=False,
        commercial_use=False,
        verified=False,
        has_results=False,
        has_processed=False,
        has_raw=False,
    ),
    prefetch_weights=prefetch_weights,
    pip_extra=(
        "refineicl @ git+https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2@003bdf68c19d3cbd59b2a676598949e9caeed36b",
    ),
)
