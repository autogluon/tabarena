from __future__ import annotations

from tabarena.systems.tabpfn_thinking.system import TabPFNThinkingSystemModel
from tabarena.utils.config_utils import SystemConfigGenerator

# One generator per TabPFN version, one configuration per effort: `_c1` is xhigh (TabArena, 1 h time limit), `_c2`
# is max (BeyondArena, the 8 h time limit for systems). The API caps an xhigh fit at 4 h and a max fit at 16 h for
# both versions. A later version gets a generator of its own here, under its own name.
gen_tabpfn_3_5_thinking = SystemConfigGenerator(
    model_cls=TabPFNThinkingSystemModel,
    name="TabPFN-3.5-Thinking",
    manual_configs=[{"model_version": "v3.5", "effort": "xhigh"}, {"model_version": "v3.5", "effort": "max"}],
)
gen_tabpfn_4_thinking = SystemConfigGenerator(
    model_cls=TabPFNThinkingSystemModel,
    name="TabPFN-4-Thinking",
    manual_configs=[{"model_version": "v4", "effort": "xhigh"}, {"model_version": "v4", "effort": "max"}],
)


if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    for generator in (gen_tabpfn_3_5_thinking, gen_tabpfn_4_thinking):
        print(
            YamlExperimentSerializer.to_yaml_str(
                experiments=generator.generate_all_system_experiments(num_random_configs=0),
            ),
        )
