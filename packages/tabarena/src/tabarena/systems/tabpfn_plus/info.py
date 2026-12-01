from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._backends.prior_labs import PRIOR_LABS_METADATA
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.tabpfn_plus.hpo import gen_tabpfn_4_plus
from tabarena.systems.tabpfn_plus.system import TabPFNPlusSystemModel

# TabPFN-4-Plus is TabPFN v4 end to end through Prior Labs' API: the hosted pipeline gets the raw task (with its group
# column) and returns predictions, so it is benchmarked as a system. The client fits and predicts in separate calls,
# but the fit only uploads and preprocesses the training table (the server reports a fit time of 0 s): the in-context
# forward pass, the model's learning, runs inside the prediction call. So the system declares `fits_at_predict=True`,
# as Chakra-Tab does: its loaded results charge the prediction call to `time_train_s` as well, and the leaderboard
# marks that train time with a dagger. Registry key `--system TabPFN-4-Plus`, config `TabPFN-4-Plus_c1`.
_tabpfn_4_plus_kwargs = dict(
    method="TabPFN-4-Plus",
    name="TabPFN-4-Plus",
    date_introduced="2026-12",
    reference_url="https://github.com/PriorLabs/tabpfn-client/blob/v0.11.1/CHANGELOG.md",
    fits_at_predict=True,
    verified=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
    **PRIOR_LABS_METADATA,
)
# The TabArena-v0.1 run (`tabpfn4api_system_30112026`) and the BeyondArena core2k run
# (`beyondarena_tabpfn4api_system_30112026`), each hosted under its own suite.
tabpfn_4_plus_method_metadata = MethodMetadata.system(
    suite="tabarena-2026-11-30",
    date="2026-11-30",
    **_tabpfn_4_plus_kwargs,
)
tabpfn_4_plus_beyondarena_metadata = MethodMetadata.system(
    suite="beyondarena-2026-11-30",
    date="2026-11-30",
    **_tabpfn_4_plus_kwargs,
)

# The hosted runs used tabpfn-client 0.11.1 with the config `{}` (the version was fixed in the wrapper then), and ran
# as `TabPFN-4-E2E`; their raw results were processed again under this name. From
# 0.11.2 the client splits a large test set over several requests itself (the same rows per request, whole groups
# together), running up to 4 of them at once: a rerun's prediction and train times on the largest test sets are not
# comparable with the hosted ones.
tabpfn_4_plus_info = SystemInfo(
    system_cls=TabPFNPlusSystemModel,
    config_generator=gen_tabpfn_4_plus,
    method_metadata=tabpfn_4_plus_method_metadata,
    pip_extra=("tabpfn-client==0.11.2",),
    prefetch_weights=None,
)
