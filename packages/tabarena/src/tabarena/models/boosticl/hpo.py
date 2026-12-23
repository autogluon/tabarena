from __future__ import annotations

from tabarena.models.boosticl.model import BoostICLModel
from tabarena.utils.config_utils import ConfigGenerator

# One fixed recipe: one bag of trees plus the pretrained head. Nothing is searched.
gen_boosticl = ConfigGenerator(
    model_cls=BoostICLModel,
    search_space={},
    manual_configs=[{}],
)

if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_boosticl.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
