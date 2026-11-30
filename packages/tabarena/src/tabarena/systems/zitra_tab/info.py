from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.zitra_tab.hpo import gen_zitra_tab
from tabarena.systems.zitra_tab.system import (
    DEFAULT_HF_REPO,
    DEFAULT_HF_REVISION,
    ZitraTabSystemModel,
)

_PIP_EXTRA = (
    "zitra-tab @ git+https://github.com/tomascupr/zitra-forecast.git@f563c63e313f04538b1d55f558348519484b988c#subdirectory=zitra-tab",
    "structured-data-models @ git+https://github.com/NVIDIA/structured-data-models.git@98f61289c7a4e1bce3b33771223ac2e123b63f19",
    "inpriora[triton] @ git+https://github.com/ai-for-data/inpriora.git@dde547d0559ee825a5e3830825c2bfff9badc6ab",
    "tabsil==0.1.0",
    "tabicl>=2.0.0",
    "autogluon.tabular[mitra]>=1.6,<1.7",
    "mitra-finetune @ git+https://huggingface.co/autogluon/mitra-finetune.git@b4701e8148dc33b00ed15d7086ff59816957cde4",
    "pytabkit>=1.5.0,<2.0",
    "tabm>=0.0.3",
    "rtdl_num_embeddings>=0.0.12",
)


def prefetch_weights() -> list:
    from zitra_tab import prefetch_weights as _prefetch

    return _prefetch(repo_id=DEFAULT_HF_REPO, revision=DEFAULT_HF_REVISION)


zitra_tab_method_metadata = MethodMetadata.system(
    method="Zitra-Tab-3.5",
    name="Zitra-Tab-3.5",
    compute="gpu",
    date="2026-11-30",
    date_introduced="2026-11-30",
    reference_url="https://huggingface.co/tomcupr/Zitra-Tab-3.5",
    organization="Zitra",
    commercial_use=True,
    license="Apache-2.0 (code); Apache-2.0 / OpenMDW-1.1 / BSD-3-Clause / MIT (weights)",
    fits_at_predict=True,
    verified=False,
)

zitra_tab_info = SystemInfo(
    system_cls=ZitraTabSystemModel,
    config_generator=gen_zitra_tab,
    method_metadata=zitra_tab_method_metadata,
    pip_extra=_PIP_EXTRA,
    prefetch_weights=prefetch_weights,
)
