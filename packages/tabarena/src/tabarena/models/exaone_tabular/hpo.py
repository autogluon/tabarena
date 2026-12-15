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
    """Use eight members per fold and cache up to 32 members on refit."""
    return {
        "n_members": 8,
        "column_cap": 500,
        "regression_pair": True,
        "classification_pair": True,
        "adaptive_ensemble": False,
        "keep_context": False,
        "ag.refit_hyperparameters": {
            "n_members": 32,
            "adaptive_ensemble": True,
            "keep_context": True,
        },
    }


gen_exaone_tabular_v15 = ConfigGenerator(
    model_cls=EXAONETabularV15Model,
    search_space={},
    manual_configs=[default_v15_config()],
)


def default_v15_fast_config() -> dict:
    """Use one robust-scaled member throughout and cache its context only on refit."""
    return {
        "n_members": 1,
        "column_cap": 500,
        "adaptive_ensemble": False,
        "keep_context": False,
        "ag.refit_hyperparameters": {
            "n_members": 1,
            "adaptive_ensemble": False,
            "keep_context": True,
        },
    }


gen_exaone_tabular_v15_fast = ConfigGenerator(
    model_cls=EXAONETabularV15FastModel,
    search_space={},
    manual_configs=[default_v15_fast_config()],
)


if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_exaone_tabular.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
