from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.tabpfn_4_api.hpo import gen_tabpfn_4_api
from tabarena.systems.tabpfn_4_api.system import TabPFN4APISystemModel

# TabPFN-4 (E2E) is TabPFN v4 end to end through Prior Labs' API: the hosted pipeline gets the raw task (with its group
# column) and returns predictions, so it is benchmarked as a system. The API cannot be inspected (tag
# closed-source-api); it uses no LLM, so `with-llm` does not apply. The API runs on GPUs; `compute` records that.
# The client fits and predicts in separate calls, but the fit only uploads and preprocesses the training table (the
# server reports a fit time of 0 s): the in-context forward pass, the model's learning, runs inside the prediction
# call. So the system declares `fits_at_predict=True`, as Chakra-Tab does: its loaded results charge the prediction
# call to `time_train_s` as well, and the leaderboard marks that train time with a dagger. License and commercial use
# follow TabPFN-3.5-Thinking (same API and terms). The registry key (`--system TabPFN-4-E2E`, config
# `TabPFN-4-E2E_c1`) stays path-safe; the leaderboard shows `name`.
_common_kwargs = dict(
    method="TabPFN-4-E2E",
    name="TabPFN-4 (E2E)",
    compute="gpu",
    date_introduced="2026-12",
    reference_url="https://github.com/PriorLabs/tabpfn-client/blob/v0.11.1/CHANGELOG.md",
    organization="Prior Labs",
    license="Proprietary (hosted API; Prior Labs terms of service)",
    commercial_use=False,
    tags=("closed-source-api",),
    fits_at_predict=True,
    verified=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)
# The TabArena-v0.1 run (`tabpfn4api_system_30112026`) and the BeyondArena core2k run
# (`beyondarena_tabpfn4api_system_30112026`), each hosted under its own suite.
tabpfn_4_api_method_metadata = MethodMetadata.system(suite="tabarena-2026-11-30", date="2026-11-30", **_common_kwargs)
tabpfn_4_api_beyondarena_metadata = MethodMetadata.system(
    suite="beyondarena-2026-11-30",
    date="2026-11-30",
    **_common_kwargs,
)

# tabpfn-client 0.11.1, the first PyPI release that selects v4.
tabpfn_4_api_info = SystemInfo(
    system_cls=TabPFN4APISystemModel,
    config_generator=gen_tabpfn_4_api,
    method_metadata=tabpfn_4_api_method_metadata,
    pip_extra=("tabpfn-client==0.11.1",),
    prefetch_weights=None,
)
