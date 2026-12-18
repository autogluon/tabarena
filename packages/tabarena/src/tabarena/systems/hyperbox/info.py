from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.hyperbox.hpo import gen_hyperbox
from tabarena.systems.hyperbox.system import HyperboxSystemModel

_hyperbox_kwargs = dict(
    suite="tabarena-2026-12-18",
    compute="cpu",
    date="2026-12-18",
    date_introduced="2026-12-14",
    reference_url="https://github.com/wakamex/hyperbox",
    organization="wakamex",
    commercial_use=True,
    license="MIT",
    verified=True,
)
_hosted_kwargs = dict(cache_type="r2", cache_kwargs={"bucket": "tabarena", "prefix": "cache"})

# The registry entry (`--system Hyperbox` in the run scripts) and one hosted entry per preset of `gen_hyperbox`.
# All three hold the TabArena run `hyperbox_18122026` (hyperbox-gbdt 0.1.2, 1 h per fit): `standard` its
# `Hyperbox_c1_default` results, `fast` its `Hyperbox_c2_default` results and `best` its `Hyperbox_c3_default` results.
hyperbox_method_metadata = MethodMetadata.system(method="Hyperbox", name="Hyperbox", **_hyperbox_kwargs)
hyperbox_standard_metadata = MethodMetadata.system(
    method="Hyperbox_standard",
    name="Hyperbox (standard)",
    **_hyperbox_kwargs,
    **_hosted_kwargs,
)
hyperbox_fast_metadata = MethodMetadata.system(
    method="Hyperbox_fast",
    name="Hyperbox (fast)",
    **_hyperbox_kwargs,
    **_hosted_kwargs,
)
hyperbox_best_metadata = MethodMetadata.system(
    method="Hyperbox_best",
    name="Hyperbox (best)",
    **_hyperbox_kwargs,
    **_hosted_kwargs,
)

hyperbox_info = SystemInfo(
    system_cls=HyperboxSystemModel,
    config_generator=gen_hyperbox,
    method_metadata=hyperbox_method_metadata,
    pip_extra=("hyperbox-gbdt==0.1.2",),
)
