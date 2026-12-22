from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.epicl.hpo import gen_epicl
from tabarena.models.epicl.model import EpICLModel

epicl_descriptor = ModelDescriptor(
    display_name="EpICL-Kumo",
    compute="gpu",
    is_bag=False,
    reference_url="https://arxiv.org/abs/2612.04473",
    organization="Inria",
    license="OpenMDW-1.1",  # the weights (they contain NVIDIA's Kumo-Tabular weights); the code is BSD-3-Clause
    date_introduced="2026-12-02",  # arXiv submission
)

# Run epicl_22122026 (BENCHMARK_LOG.md): a subset submission, the 8 regression datasets with at most 10,000 training
# rows, every split, on a SkyPilot pool of 32 RTX PRO 6000. The larger tables are imputed on the leaderboard.
epicl_method_metadata = epicl_descriptor.method_metadata(
    method="EpICL-Kumo",
    ag_key="TA-EPICL-KUMO",
    config_default="EpICL-Kumo_c1_default_BAG_L1",
    can_hpo=False,
    validation_protocol="8x1",
    suite="tabarena-2026-12-22",
    date="2026-12-22",
    verified=False,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

epicl_info = ModelInfo(
    model_cls=EpICLModel,
    search_space=gen_epicl,
    method_metadata=epicl_method_metadata,
    pip_extra=("epicl==0.1.0",),
    prefetch_weights=EpICLModel.prefetch_weights,
)
