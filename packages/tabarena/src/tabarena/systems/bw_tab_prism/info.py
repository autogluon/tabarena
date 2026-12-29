from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.bw_tab_prism.hpo import gen_bw_tab_prism
from tabarena.systems.bw_tab_prism.system import BWTabPrismSystemModel
from tabarena.utils.training_data import TrainingData

bw_tab_prism_method_metadata = MethodMetadata.system(
    method="BW_TAB_PRISM",
    name="BW-TAB-PRISM",
    suite="tabarena-2026-12-29",
    compute="gpu",
    date="2026-12-29",
    date_introduced="2026-12",
    reference_url="https://github.com/c1theo/BW-TAB-PRISM",
    organization="BespokeWorks AI",
    license="Apache-2.0 / BSD-3-Clause / MIT / Prior Labs License v1.1",
    commercial_use=True,
    tags=(),
    verified=False,
)

bw_tab_prism_info = SystemInfo(
    system_cls=BWTabPrismSystemModel,
    config_generator=gen_bw_tab_prism,
    method_metadata=bw_tab_prism_method_metadata,
    pip_extra=(
        "tabicl>=2.0.0",
        "tabpfn==2.2.1",
        "catboost>=1.2",
        "lightgbm>=4.0",
        "xgboost>=2.0",
    ),
    prefetch_weights=None,
    training_data=TrainingData(
        trained_on_real_data=False,
        source=(
            "https://arxiv.org/abs/2602.11139 (TabICLv2, Sec. 3); "
            "https://www.nature.com/articles/s41586-024-08328-6 (TabPFN v2)"
        ),
        note=(
            "Pretrained arms (TabICLv2 BSD-3-Clause and TabPFN v2 ModelVersion.V2) are trained "
            "exclusively on synthetic SCM priors; GBDT, ARD-RKHS, and PLR-SwiGLU arms fit from "
            "scratch on each training split."
        ),
    ),
)
