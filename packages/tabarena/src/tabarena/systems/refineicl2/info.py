# SPDX-License-Identifier: MIT
from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.refineicl2.hpo import gen_refineicl2
from tabarena.systems.refineicl2.system import RefineICLSystem

_REPO = "https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2"
_REVISION = "51d5a61239a517c86d9d3b1cba2ffd7441b2e1f5"


def prefetch_weights() -> None:
    """Cache the two predictive checkpoints and the frozen text encoder."""
    from huggingface_hub import constants, snapshot_download
    from refineicl_thinking import semantic
    from refineicl_thinking.weights import checkpoint

    checkpoint(regression=False)
    checkpoint(regression=True)
    encoder = RefineICLSystem.hub_weights[1]
    snapshot_download(
        semantic.REPOSITORY,
        revision=semantic.REVISION,
        allow_patterns=list(encoder["files"]),
        local_files_only=constants.HF_HUB_OFFLINE,
    )


def _info(generator, *, fits_at_predict: bool) -> SystemInfo:
    return SystemInfo(
        system_cls=RefineICLSystem,
        config_generator=generator,
        method_metadata=MethodMetadata.system(
            method=generator.name,
            name=generator.name,
            display_name="RefineICL2-thinking",
            suite="refineicl2-2026-12-22",
            compute="gpu",
            reference_url=_REPO,
            organization="inclusionAI",
            license="MITNC-1.0",
            commercial_use=False,
            fits_at_predict=fits_at_predict,
            verified=False,
            has_results=False,
            has_processed=False,
            has_raw=False,
        ),
        prefetch_weights=prefetch_weights,
        pip_extra=(f"refineicl-thinking @ git+{_REPO}@{_REVISION}#subdirectory=integrations/thinking",),
    )


refineicl2_info = _info(gen_refineicl2, fits_at_predict=False)
