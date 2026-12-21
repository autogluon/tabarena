from __future__ import annotations

from tabarena.models.tabpoint.model import TabPOINTModel
from tabarena.utils.config_utils import ConfigGenerator

#: The default configuration only: the prediction protocol is fixed and has no hyperparameters to search.
gen_tabpoint = ConfigGenerator(
    model_cls=TabPOINTModel,
    search_space={},
    manual_configs=[{}],
)


if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_tabpoint.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
