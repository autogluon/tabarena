from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._backends.prior_labs import PRIOR_LABS_METADATA
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.tabpfn_thinking.hpo import gen_tabpfn_3_5_thinking, gen_tabpfn_4_thinking
from tabarena.systems.tabpfn_thinking.system import TabPFNThinkingSystemModel

# TabPFN in thinking mode searches, tunes and ensembles inside its time budget on Prior Labs' servers, so it is
# benchmarked as a system. The client fits and predicts in separate calls and the search runs in the fit, so a
# result's `time_train_s` holds it (`fits_at_predict=False`). The client version, the model sent, the service version
# and the server-side timings are recorded with every result.
_thinking_kwargs = dict(
    reference_url="https://docs.priorlabs.ai/capabilities/thinking-mode",
    fits_at_predict=False,
    **PRIOR_LABS_METADATA,
)
_hosted_kwargs = dict(cache_type="r2", cache_kwargs={"bucket": "tabarena", "prefix": "cache"})

# TabPFN-3.5-Thinking. The registry entry (`--system TabPFN-3.5-Thinking` in the audit and the run scripts) and one
# hosted entry per effort. `xhigh` holds the TabArena run's `TabPFN-3.5-Thinking_c1_default` results
# (`tabpfn35thinking_17112026`, 1 h per fit). `max` holds the BeyondArena run's `TabPFN-3.5-Thinking_c2` results
# (`beyondarena_tabpfn35thinking_core2k_19112026`, 8 h per fit, the BeyondArena time limit for systems). Both runs
# used tabpfn-client 0.10.1 with the configs `{"effort": ...}`, which sent no model version, so the server's default
# for thinking (v3.5 then) served them; the configs now name v3.5.
_tabpfn_3_5_kwargs = dict(date_introduced="2026-11", verified=True, **_thinking_kwargs)
_tabpfn_3_5_tabarena_kwargs = dict(suite="tabarena-2026-11-17", date="2026-11-17", **_tabpfn_3_5_kwargs)
tabpfn_3_5_thinking_method_metadata = MethodMetadata.system(
    method="TabPFN-3.5-Thinking",
    name="TabPFN-3.5-Thinking",
    **_tabpfn_3_5_tabarena_kwargs,
)
tabpfn_3_5_thinking_xhigh_metadata = MethodMetadata.system(
    method="TabPFN-3.5-Thinking_xhigh",
    name="TabPFN-3.5-Thinking (xhigh)",
    **_tabpfn_3_5_tabarena_kwargs,
    **_hosted_kwargs,
)
tabpfn_3_5_thinking_max_metadata = MethodMetadata.system(
    method="TabPFN-3.5-Thinking_max",
    name="TabPFN-3.5-Thinking (max)",
    suite="beyondarena-2026-11-19",
    date="2026-11-19",
    **_tabpfn_3_5_kwargs,
    **_hosted_kwargs,
)
tabpfn_3_5_thinking_info = SystemInfo(
    system_cls=TabPFNThinkingSystemModel,
    config_generator=gen_tabpfn_3_5_thinking,
    method_metadata=tabpfn_3_5_thinking_method_metadata,
    pip_extra=("tabpfn-client==0.11.2",),
    prefetch_weights=None,
)

# TabPFN-4-Thinking: the registry entry (`--system TabPFN-4-Thinking`) and one hosted entry per effort. `xhigh` holds
# the TabArena run's `TabPFN-4-Thinking_c1_default` results (`tabpfn4thinking_01122026`, 1 h per fit). `max` holds the
# BeyondArena run's `TabPFN-4-Thinking_c2` results (`beyondarena_tabpfn4thinking_core2k_01122026`, 8 h per fit). Both
# are signed off by Prior Labs. tabpfn-client 0.11.2 is the first release that runs v4 in thinking mode.
_tabpfn_4_kwargs = dict(date_introduced="2026-12", verified=True, **_thinking_kwargs)
_tabpfn_4_tabarena_kwargs = dict(suite="tabarena-2026-12-01", date="2026-12-01", **_tabpfn_4_kwargs)
tabpfn_4_thinking_method_metadata = MethodMetadata.system(
    method="TabPFN-4-Thinking",
    name="TabPFN-4-Thinking",
    **_tabpfn_4_tabarena_kwargs,
)
tabpfn_4_thinking_xhigh_metadata = MethodMetadata.system(
    method="TabPFN-4-Thinking_xhigh",
    name="TabPFN-4-Thinking (xhigh)",
    **_tabpfn_4_tabarena_kwargs,
    **_hosted_kwargs,
)
tabpfn_4_thinking_max_metadata = MethodMetadata.system(
    method="TabPFN-4-Thinking_max",
    name="TabPFN-4-Thinking (max)",
    suite="beyondarena-2026-12-01",
    date="2026-12-01",
    **_tabpfn_4_kwargs,
    **_hosted_kwargs,
)
tabpfn_4_thinking_info = SystemInfo(
    system_cls=TabPFNThinkingSystemModel,
    config_generator=gen_tabpfn_4_thinking,
    method_metadata=tabpfn_4_thinking_method_metadata,
    pip_extra=("tabpfn-client==0.11.2",),
    prefetch_weights=None,
)
