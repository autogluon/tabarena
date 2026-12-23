from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.systems._system_info import SystemInfo
from tabarena.systems.autoprognosis.hpo import gen_autoprognosis
from tabarena.systems.autoprognosis.system import AutoPrognosisSystemModel

autoprognosis_method_metadata = MethodMetadata.system(
    method="AutoPrognosis",
    name="AutoPrognosis",
    suite="tabarena-2026-12-22",
    date="2026-12-22",
    date_introduced="2018-07",
    compute="cpu",
    reference_url="https://github.com/ahmedmalaa/AutoPrognosis",
    organization="ahmedmalaa",
    license="Apache-2.0",
    commercial_use=True,
    tags=(),
    verified=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

autoprognosis_info = SystemInfo(
    system_cls=AutoPrognosisSystemModel,
    config_generator=gen_autoprognosis,
    method_metadata=autoprognosis_method_metadata,
    pip_extra=(
        "autoprognosis-icml[full] @ git+https://github.com/ahmedmalaa/AutoPrognosis.git@d1264facfde46c64dfc5bcc9e8510be0974e694e",
    ),
)
