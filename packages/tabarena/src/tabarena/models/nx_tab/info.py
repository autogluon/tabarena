from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.models._model_info import ModelInfo
from tabarena.models.nx_tab.hpo import gen_nx_tab
from tabarena.models.nx_tab.model import NXTabModel
from tabarena.utils.training_data import TrainingData

_PIP_EXTRA = (
    "nx-tab @ git+https://github.com/NeuralX-Lab/NX-Tab.git@03570ce9ba429e3b20a3bdefc70ec3fb2a34b54f",
    "structured-data-models @ git+https://github.com/NVIDIA/structured-data-models.git@98f61289c7a4e1bce3b33771223ac2e123b63f19",
)

nx_tab_method_metadata = MethodMetadata.config(
    method="NX-Tab",
    ag_key=NXTabModel.ag_key,
    config_default="NX-Tab_c1_default_BAG_L1",
    can_hpo=False,
    compute="gpu",
    display_name="NX-Tab",
    reference_url="https://github.com/NeuralX-Lab/NX-Tab",
    organization="Neural-X Lab",
    license="NX-Tab Non-Commercial Research and Education License v1.0",
    commercial_use=False,
    date_introduced="2026-12-27",
    verified=False,
)

nx_tab_info = ModelInfo(
    model_cls=NXTabModel,
    search_space=gen_nx_tab,
    method_metadata=nx_tab_method_metadata,
    pip_extra=_PIP_EXTRA,
    prefetch_weights=NXTabModel.prefetch_weights,
    training_data=TrainingData(
        trained_on_real_data=False,
        source="https://github.com/NeuralX-Lab/NX-Tab#training-and-evaluation",
        note=(
            "BeyondArena was used for model design and selection, including comparisons with "
            "Kumo-Tabular-Medium on core2k; TabArena results were also inspected during development."
        ),
    ),
)
