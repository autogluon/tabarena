from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.firepfn.hpo import gen_firepfn
from tabarena.models.firepfn.model import FirePFNModel, prefetch_weights

#: Keep in sync with the `firepfn` extra in pyproject.toml. The release is an alpha, so it is pinned exactly.
#: mamba-ssm, a dependency of firepfn, needs a prebuilt wheel that matches torch (see the extra's comment).
_PIP_EXTRA = ("FirePFN==0.0.1a0", "flash-linear-attention==0.6.0")

#: Intrinsic facts shared by every run of the model.
firepfn_descriptor = ModelDescriptor(
    display_name="FirePFN",
    compute="gpu",
    is_bag=False,
    reference_url="https://arxiv.org/abs/2612.05628",
    # The authors come from several institutions and asked to be shown under the FirePFN logo
    # (autogluon/tabarena#771): assets/firepfn-logo.png of LUH-AI/FirePFN@2295c966, which the
    # leaderboard Space maps to "FirePFN" in `ORGANIZATION_LOGOS` (update-leaderboard, Step 1b).
    organization="FirePFN",
    # Code and FirePFN weights BSD-3-Clause; the frozen Kumo-Tabular encoder in the checkpoint OpenMDW-1.1.
    license="BSD-3-Clause AND OpenMDW-1.1",
    commercial_use=True,
    date_introduced="2026-12",
)

firepfn_method_metadata = firepfn_descriptor.method_metadata(
    method="FirePFN",
    ag_key="TA-FIREPFN",
    model_key="FIREPFN",
    config_default="FirePFN_c1_default_BAG_L1",
    can_hpo=False,
    date="2026-12-04",
    validation_protocol="8x1",
    suite="tabarena-2026-12-04",
    verified=False,  # the authors have not confirmed the run (autogluon/tabarena#771)
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

firepfn_info = ModelInfo(
    model_cls=FirePFNModel,
    search_space=gen_firepfn,
    method_metadata=firepfn_method_metadata,
    pip_extra=_PIP_EXTRA,
    prefetch_weights=prefetch_weights,
)
