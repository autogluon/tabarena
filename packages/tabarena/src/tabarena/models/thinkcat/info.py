from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.thinkcat.hpo import gen_thinkcat_small
from tabarena.models.thinkcat.model import ThinkcatSmallModel
from tabarena.utils.training_data import TrainingData

#: Keep in sync with the `thinkcat` extra in packages/tabarena/pyproject.toml.
_PIP_EXTRA = ("thinkcat==1.0.2",)

thinkcat_small_descriptor = ModelDescriptor(
    display_name="Thinkcat-Small",
    compute="gpu",
    is_bag=False,
    reference_url="https://github.com/Thinkcat-Labs/Thinkcat",
    organization="Thinkcat Labs",
    commercial_use=False,
    license="Thinkcat Non-Commercial Model License v1.0",
    date_introduced="2026-12-23",
)

thinkcat_small_method_metadata = thinkcat_small_descriptor.method_metadata(
    method="Thinkcat-Small",
    ag_key=ThinkcatSmallModel.ag_key,
    model_key="THINKCAT-SMALL",
    config_default="Thinkcat-Small_c1_default_BAG_L1",
    can_hpo=False,
    validation_protocol="8x1",
)

_TRAINING_DATA = TrainingData(
    trained_on_real_data=False,
    source=(
        "https://github.com/autogluon/tabarena/pull/845 (author statement) and "
        "https://github.com/Thinkcat-Labs/Thinkcat: pretrained solely on synthetic tables"
    ),
    note="Public tabular benchmarks were used only for offline validation and checkpoint selection, never for training.",
)

thinkcat_small_info = ModelInfo(
    model_cls=ThinkcatSmallModel,
    search_space=gen_thinkcat_small,
    method_metadata=thinkcat_small_method_metadata,
    pip_extra=_PIP_EXTRA,
    prefetch_weights=ThinkcatSmallModel.prefetch_weights,
    training_data=_TRAINING_DATA,
)
