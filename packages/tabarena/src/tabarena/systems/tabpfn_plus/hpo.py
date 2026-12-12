from __future__ import annotations

from tabarena.systems.tabpfn_plus.system import TabPFNPlusSystemModel
from tabarena.utils.config_utils import SystemConfigGenerator

# One generator per TabPFN version, one configuration each: the model as `create_default_for_version` serves it. A
# later version gets a generator of its own here, under its own name.
gen_tabpfn_4_plus = SystemConfigGenerator(
    model_cls=TabPFNPlusSystemModel,
    name="TabPFN-4-Plus",
    manual_configs=[{"model_version": "v4"}],
)


if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_tabpfn_4_plus.generate_all_system_experiments(num_random_configs=0),
        ),
    )
