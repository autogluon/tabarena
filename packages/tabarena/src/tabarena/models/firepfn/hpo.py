from __future__ import annotations

from tabarena.models.firepfn.model import FirePFNModel
from tabarena.utils.config_utils import ConfigGenerator

# One released checkpoint and the authors' recipe: the default configuration only.
gen_firepfn = ConfigGenerator(
    model_cls=FirePFNModel,
    search_space={},
    manual_configs=[{}],
)

if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_firepfn.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
