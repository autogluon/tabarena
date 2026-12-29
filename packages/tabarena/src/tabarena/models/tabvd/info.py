from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.tabvd.hpo import gen_tabvd_small_v1p0
from tabarena.models.tabvd.model import TabVDSmallV1p0Model
from tabarena.utils.training_data import TrainingData

# The package has no PyPI release: version 0.3.2 is installed from its repository at a pinned commit. It needs no
# other pin, since its inference recipes are its own code. Keep in sync with the `tabvd` extra in pyproject.toml.
_PIP_EXTRA: tuple[str, ...] = (
    "tabvd @ git+https://github.com/VDriveLab/tabvd.git@8344e5e85fa9d835778d8997278e270f50ec7a1f",
)

#: Intrinsic facts shared by every run of the model.
tabvd_small_v1p0_descriptor = ModelDescriptor(
    display_name="TabVD-Small-v1.0",
    compute="gpu",
    is_bag=False,
    reference_url="https://huggingface.co/vdrivelab/tabvd-small-v1.0",
    organization="VDrive Lab",
    # The code is Apache-2.0; the weights' own license decides how the model may be used.
    license="TabVD Non-Commercial Model Weights License",
    commercial_use=False,
    date_introduced="2026-12-29",  # the first public commits of the package and of the weights
)

tabvd_small_v1p0_method_metadata = tabvd_small_v1p0_descriptor.method_metadata(
    method="TabVD-Small-v1.0",
    ag_key="TA-TABVD-SMALL-V1.0",
    can_hpo=False,
    date="2026-12-29",
    validation_protocol="8x1",
    verified=False,
)

_TRAINING_DATA = TrainingData(
    trained_on_real_data=False,
    source=(
        "https://huggingface.co/vdrivelab/tabvd-small-v1.0, first section, and "
        "https://github.com/VDriveLab/tabvd/blob/main/docs/model.md, 'Training data': synthetic tables alone"
    ),
)

tabvd_small_v1p0_info = ModelInfo(
    model_cls=TabVDSmallV1p0Model,
    search_space=gen_tabvd_small_v1p0,
    method_metadata=tabvd_small_v1p0_method_metadata,
    pip_extra=_PIP_EXTRA,
    prefetch_weights=TabVDSmallV1p0Model.prefetch_weights,
    training_data=_TRAINING_DATA,
)
