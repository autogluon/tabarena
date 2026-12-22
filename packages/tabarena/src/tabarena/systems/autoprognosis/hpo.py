from __future__ import annotations

from tabarena.legacy.benchmark.experiment.model_constraints import ModelConstraints
from tabarena.systems.autoprognosis.system import AutoPrognosisSystemModel
from tabarena.utils.config_utils import SystemConfigGenerator


class _AutoPrognosisConfigGenerator(SystemConfigGenerator):
    """Exclude regression when the standard benchmark bundle builds this system."""

    def generate_all_system_experiments(self, *args, **kwargs):
        kwargs.setdefault("model_constraints", ModelConstraints(regression_support=False))
        return super().generate_all_system_experiments(*args, **kwargs)


gen_autoprognosis = _AutoPrognosisConfigGenerator(
    model_cls=AutoPrognosisSystemModel,
    name="AutoPrognosis",
    manual_configs=[{}],
)
