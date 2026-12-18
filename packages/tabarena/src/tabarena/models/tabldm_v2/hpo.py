from __future__ import annotations

from tabarena.models.tabldm_v2.model import TabLDMv2Model
from tabarena.utils.config_utils import ConfigGenerator

gen_tabldm_v2 = ConfigGenerator(
    model_cls=TabLDMv2Model,
    search_space={},
    manual_configs=[{}],
)


if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_tabldm_v2.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
