from __future__ import annotations

from tabarena.models.tabsil.model import TabSilModel
from tabarena.utils.config_utils import ConfigGenerator


def default_config() -> dict:
    """The default config: the train context only for the refit model.

    The bagged fold models predict their out-of-fold rows once and are then dropped (``refit_folds``), so
    they run the training and test rows through the network together; the refit model, which serves every
    later prediction, keeps the train context at fit and predicts the test rows alone.
    """
    return {"train_context": False, "ag.refit_hyperparameters": {"train_context": True}}


#: The default configuration only, like the other foundation models without a search space.
gen_tabsil = ConfigGenerator(
    model_cls=TabSilModel,
    search_space={},
    manual_configs=[default_config()],
)


if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_tabsil.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
