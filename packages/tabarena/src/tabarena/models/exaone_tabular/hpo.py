from __future__ import annotations

from tabarena.models.exaone_tabular.model import EXAONETabularModel
from tabarena.models.exaone_tabular.model_v15 import EXAONETabularV15FastModel, EXAONETabularV15Model
from tabarena.utils.config_utils import ConfigGenerator

gen_exaone_tabular = ConfigGenerator(
    model_cls=EXAONETabularModel,
    search_space={},
    manual_configs=[{}],
)


def default_v15_config() -> dict:
    """Cache the training context only in the refit model."""
    return {"ag.refit_hyperparameters": {"keep_context": True}}


gen_exaone_tabular_v15 = ConfigGenerator(
    model_cls=EXAONETabularV15Model,
    search_space={},
    manual_configs=[default_v15_config()],
)


gen_exaone_tabular_v15_fast = ConfigGenerator(
    model_cls=EXAONETabularV15FastModel,
    search_space={},
    manual_configs=[default_v15_config()],
)


if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_exaone_tabular.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
