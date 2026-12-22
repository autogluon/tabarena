from __future__ import annotations

from tabarena.models.tabpfn_3.model import TabPFN3Model
from tabarena.utils.config_utils import ConfigGenerator

gen_tabpfn_3 = ConfigGenerator(
    model_cls=TabPFN3Model,
    search_space={},
    manual_configs=[{}],
)


if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_tabpfn_3.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
