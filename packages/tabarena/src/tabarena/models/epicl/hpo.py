from __future__ import annotations

from tabarena.models.epicl.model import EpICLModel
from tabarena.utils.config_utils import ConfigGenerator

# The package defaults only (EpICL L, 16 estimators, exact conditioning): the model has no tuning step, as in the paper.
gen_epicl = ConfigGenerator(
    model_cls=EpICLModel,
    search_space={},
    manual_configs=[{}],
)

if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_epicl.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
