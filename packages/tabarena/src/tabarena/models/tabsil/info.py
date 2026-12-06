from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.tabsil.hpo import gen_tabsil
from tabarena.models.tabsil.model import TabSilModel

#: Keep in sync with the `tabsil` extra in pyproject.toml.
_PIP_EXTRA = ("tabsil==0.2.2",)

#: The weights the wrapper loads, ``aiden-jeon/tabsil-1-5`` at the ``v1.5`` commit (tabsil 0.2.2).
tabsil_1_5_descriptor = ModelDescriptor(
    display_name="TabSil 1.5",
    compute="gpu",
    is_bag=False,
    reference_url="https://github.com/Aiden-Jeon/tabsil",
    organization="Aiden-Jeon",
    license="Apache-2.0",
    date_introduced="2026-12-04",  # the public release of the 1.5 weights and tabsil 0.2.2
)

# Run tabsil15_06122026 (BENCHMARK_LOG.md): the maintainers' run of #770 on all 816 TabArena-v0.1 splits, tabsil
# 0.2.2 with the 1.5 weights (dc1cdfaf), on spot RTX PRO 6000 workers. It reproduces the authors' TabArena-Lite results.
tabsil_1_5_method_metadata = tabsil_1_5_descriptor.method_metadata(
    method="TabSil-1.5",
    ag_key=TabSilModel.ag_key,
    config_default="TabSil-1.5_c1_default_BAG_L1",
    can_hpo=False,
    date="2026-12-06",
    validation_protocol="8x1",
    suite="tabarena-2026-12-06",
    verified=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

#: The first weights, ``aiden-jeon/tabsil`` at the ``v1`` commit (``bc7c0d9b``) with tabsil 0.1.0, which only
#: the hosted TabSil results use.
tabsil_descriptor = ModelDescriptor(
    display_name="TabSil",
    compute="gpu",
    is_bag=False,
    reference_url="https://github.com/Aiden-Jeon/tabsil",
    organization="Aiden-Jeon",
    license="Apache-2.0",
    date_introduced="2026-11-24",  # the Hub upload of the v1 weights
)

# Run tabsil_25112026 (BENCHMARK_LOG.md): the maintainers' run of #753 on all 816 TabArena-v0.1 splits, tabsil 0.1.0
# with the v1 weights (bc7c0d9b), on spot RTX PRO 6000 workers. It reproduces the authors' TabArena-Lite results.
# Superseded by TabSil-1.5 above; these results stay as they are.
tabsil_method_metadata = tabsil_descriptor.method_metadata(
    method="TabSil",
    ag_key="TA-TABSIL",
    config_default="TabSil_c1_default_BAG_L1",
    can_hpo=False,
    date="2026-11-25",
    validation_protocol="8x1",
    suite="tabarena-2026-11-25",
    verified=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

tabsil_info = ModelInfo(
    model_cls=TabSilModel,
    search_space=gen_tabsil,
    method_metadata=tabsil_1_5_method_metadata,
    pip_extra=_PIP_EXTRA,
    prefetch_weights=TabSilModel.prefetch_weights,
)
