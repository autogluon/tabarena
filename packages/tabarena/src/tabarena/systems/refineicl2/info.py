# SPDX-License-Identifier: MIT
from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.refineicl2.hpo import gen_bcs, gen_brs, gen_tcs, gen_trs
from tabarena.systems.refineicl2.system import RefineICLSystem

_REPO = "https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2"
_REVISION = "7ea3d9955cb8eb4194ace3a893350538524b0d09"


def prefetch_weights() -> None:
    """Cache both pinned checkpoints through the same loader used at fit time."""
    from refineicl.arena import checkpoint

    checkpoint(regression=False)
    checkpoint(regression=True)


def _info(generator, *, fits_at_predict: bool) -> SystemInfo:
    return SystemInfo(
        system_cls=RefineICLSystem,
        config_generator=generator,
        method_metadata=MethodMetadata.system(
            method=generator.name,
            name=generator.name,
            display_name="RefineICLV2-Thinking",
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
        pip_extra=(f"refineicl[arena] @ git+{_REPO}@{_REVISION}",),
    )


tcs_info = _info(gen_tcs, fits_at_predict=False)
trs_info = _info(gen_trs, fits_at_predict=True)
bcs_info = _info(gen_bcs, fits_at_predict=False)
brs_info = _info(gen_brs, fits_at_predict=True)
