from __future__ import annotations

from tabarena.models._method_metadata import ModelDescriptor
from tabarena.models._model_info import ModelInfo
from tabarena.models.lattice_1_1.hpo import gen_lattice11, gen_lattice11_tiny
from tabarena.models.lattice_1_1.model import Lattice11Model, Lattice11TinyModel

_PIP_EXTRA = (
    "hachure-lattice-v11 @ git+https://github.com/hachure-ai/Lattice.git@4aed66c8e174701d2e9f2f77c69c415ccc81e8b6",
    "torch==2.14.1",
    "triton==3.8.0; sys_platform == 'linux'",
)


def _model_info(name: str, model_cls: type[Lattice11Model], generator) -> ModelInfo:
    descriptor = ModelDescriptor(
        display_name=name,
        compute="gpu",
        is_bag=False,
        reference_url="https://github.com/hachure-ai/Lattice",
        organization="Nanjing University",
        license="CC-BY-NC-4.0 (weights)",
        commercial_use=False,
        date_introduced="2026-12",
    )
    metadata = descriptor.method_metadata(
        method=name,
        ag_key=model_cls.ag_key,
        config_default=f"{name}_c1_default_BAG_L1",
        can_hpo=False,
        validation_protocol="8x1",
        verified=False,
        has_raw=False,
        has_processed=False,
        has_results=False,
    )
    return ModelInfo(
        model_cls=model_cls,
        search_space=generator,
        method_metadata=metadata,
        pip_extra=_PIP_EXTRA,
        prefetch_weights=model_cls.prefetch_weights,
    )


lattice11_info = _model_info("Lattice-1.1", Lattice11Model, gen_lattice11)
lattice11_tiny_info = _model_info("Lattice-1.1-tiny", Lattice11TinyModel, gen_lattice11_tiny)
