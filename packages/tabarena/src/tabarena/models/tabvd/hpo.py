from __future__ import annotations

from tabarena.models.tabvd.model import TabVDSmallV1p0Model
from tabarena.utils.config_utils import ConfigGenerator


def default_config() -> dict:
    """The default config: the released checkpoint with its 8-member ensemble, the context cache only for the refit.

    The bagged fold models predict their out-of-fold rows once and are then dropped (``refit_folds``), so
    they run without the cache; the refit model, which serves every later prediction, builds it.
    """
    return {"fit_mode": "fit_preprocessors", "ag.refit_hyperparameters": {"fit_mode": "fit_with_cache"}}


#: One config. The model has no training loop on the task, so there is nothing to search.
gen_tabvd_small_v1p0 = ConfigGenerator(
    model_cls=TabVDSmallV1p0Model,
    search_space={},
    manual_configs=[default_config()],
)


if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_tabvd_small_v1p0.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
