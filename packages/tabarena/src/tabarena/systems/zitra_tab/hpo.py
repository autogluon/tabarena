from __future__ import annotations

from tabarena.systems.zitra_tab.system import ZitraTabSystemModel
from tabarena.utils.config_utils import SystemConfigGenerator

gen_zitra_tab = SystemConfigGenerator(
    model_cls=ZitraTabSystemModel,
    name="Zitra-Tab-3.5",
    manual_configs=[{}],
)


if __name__ == "__main__":
    from tabarena.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_zitra_tab.generate_all_system_experiments(
                num_random_configs=0,
            ),
        ),
    )
