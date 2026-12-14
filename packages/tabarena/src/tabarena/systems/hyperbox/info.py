from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.hyperbox.hpo import gen_hyperbox
from tabarena.systems.hyperbox.system import HyperboxSystemModel

hyperbox_method_metadata = MethodMetadata.system(
    method="Hyperbox",
    name="Hyperbox",
    suite="tabarena-2026-12-14",
    compute="cpu",
    date="2026-12-14",
    date_introduced="2026-12-14",
    reference_url="https://github.com/wakamex/hyperbox",
    organization="wakamex",
    commercial_use=True,
    license="MIT",
    verified=False,
)

hyperbox_info = SystemInfo(
    system_cls=HyperboxSystemModel,
    config_generator=gen_hyperbox,
    method_metadata=hyperbox_method_metadata,
    pip_extra=("hyperbox-gbdt==0.1.0",),
)
