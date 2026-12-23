from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.lightpfn_2.hpo import gen_lightpfn_2
from tabarena.models.lightpfn_2.model import LightPFN2Model, prefetch_weights
from tabarena.utils.training_data import TrainingData

lightpfn_2_descriptor = ModelDescriptor(
    display_name="LightPFN-2",
    compute="gpu",
    is_bag=False,
    reference_url="https://github.com/GioOtto/LightPFN",
    license="Apache-2.0",
    commercial_use=True,
    date_introduced="2026-12-08",
)

lightpfn_2_method_metadata = lightpfn_2_descriptor.method_metadata(
    method="LightPFN-2",
    ag_key="TA-LIGHTPFN-2",
    model_key="LIGHTPFN2",
    config_default="LightPFN-2_c1_default_BAG_L1",
    can_hpo=False,
    validation_protocol="8x1",
    # Run lightpfn201_08122026 (SkyPilot pools, RTX PRO 6000, BENCHMARK_LOG.md): all 816 splits at 3fee815d,
    # lightpfn 2.0.1, weights ueuegio/LightPFN@9bada837, torch 2.15.0.
    date="2026-12-08",
    suite="tabarena-2026-12-08",
    verified=True,
    cache_type="r2",
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
)

_TRAINING_DATA = TrainingData(
    trained_on_real_data=False,
    source="https://huggingface.co/ueuegio/LightPFN, 'Models': synthetic tables alone",
    note="Checkpoints were chosen on real data without TabArena, and the ensemble on TabArena-Lite.",
)

lightpfn_2_info = ModelInfo(
    model_cls=LightPFN2Model,
    search_space=gen_lightpfn_2,
    method_metadata=lightpfn_2_method_metadata,
    pip_extra=("lightpfn==2.0.1",),
    prefetch_weights=prefetch_weights,
    training_data=_TRAINING_DATA,
)
