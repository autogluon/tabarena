from __future__ import annotations

from tabarena.systems.tabpfn_4_api.system import TabPFN4APISystemModel
from tabarena.utils.config_utils import SystemConfigGenerator

# One configuration: the model as `create_default_for_version(ModelVersion.V4)` serves it. v4 has no thinking
# mode yet; a thinking effort becomes a config of its own once the API offers it.
gen_tabpfn_4_api = SystemConfigGenerator(
    model_cls=TabPFN4APISystemModel,
    name="TabPFN-4-E2E",
    manual_configs=[{}],
)


if __name__ == "__main__":
    from tabarena.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_tabpfn_4_api.generate_all_system_experiments(num_random_configs=0),
        ),
    )
