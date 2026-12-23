from __future__ import annotations

import dataclasses

import pytest

from tabarena.method.settings import MethodSettings, class_settings, declared_pipeline, settings_of
from tabarena.pipeline import DEFAULT_PIPELINE, DefaultValidation, StratifiedSubsample, ref_of


def test_a_model_class_states_pipeline_elements_as_data_and_its_settings_hold_them():
    rule = StratifiedSubsample(max_rows=1_000, above_classes=10)

    class Declares:
        ag_key, ag_name = "DECLARES", "Declares"
        pipeline_elements = {"sampler": dataclasses.asdict(ref_of(rule)), "calibration": None}

    class Plain:
        ag_key, ag_name = "PLAIN", "Plain"

    assert class_settings(Declares).pipeline == DEFAULT_PIPELINE.replace(sampler=rule, calibration=None)
    assert declared_pipeline(Plain) is None and class_settings(Plain).pipeline == DEFAULT_PIPELINE

    class Smaller(Declares):
        ag_key = "SMALLER"

    assert class_settings(Smaller).pipeline.sampler == rule, "a subclass has the elements of its base"
    # a config and a study still set their own elements on top of what the class states
    own = settings_of(Declares, {"pipe.text.n_components": 8}, study={"decision": None}).pipeline
    assert own.sampler == rule and own.calibration is None and own.decision is None
    assert own.features["text"].n_components == 8

    class Wrong:
        ag_key, ag_name = "WRONG", "Wrong"
        pipeline_elements = {"sampling": None}

    with pytest.raises(ValueError, match=r"Wrong.pipeline_elements names \['sampling'\]"):
        class_settings(Wrong)

    class Both(Declares):
        settings = MethodSettings(key="BOTH", name="Both")

    with pytest.raises(ValueError, match="Both states `settings` and `pipeline_elements`"):
        class_settings(Both)


def test_a_column_limit_of_autogluon_is_not_taken_over_and_one_the_method_states_is():
    class Stock:
        ag_key, ag_name = "STOCK", "Stock"

        def __init__(self, problem_type: str):
            pass

        def _get_default_auxiliary_params(self) -> dict:
            return {"max_rows": 10_000, "max_features": 500, "max_classes": 10}

        def _get_tags(self) -> dict:
            return {}

    stock = class_settings(Stock)
    assert stock.max_features is None, "a column limit of AutoGluon would only skip the wide tasks"
    assert (stock.max_rows, stock.max_classes) == (10_000, 10)

    class Measured:
        settings = MethodSettings(key="MEASURED", max_features=2_000)

    assert class_settings(Measured).max_features == 2_000


def test_a_fallback_step_fits_on_fewer_rows_through_the_sampler_of_its_config():
    from tabarena.method.settings import fallback_config
    from tabarena.models._fallbacks import row_cap

    class Capped:
        ag_key, ag_name = "CAPPED", "Capped"
        fallbacks = (row_cap(500_000, 1_000_000_000),)

    step = row_cap(500_000, 1_000_000_000)["pipe.sampler"]
    assert step == dataclasses.asdict(ref_of(StratifiedSubsample(max_rows=500_000, max_cells=1_000_000_000)))
    config = fallback_config(class_settings(Capped), {"n_estimators": 10}, 1)
    settings = settings_of(Capped, config)
    assert settings.pipeline.sampler == StratifiedSubsample(max_rows=500_000, max_cells=1_000_000_000)
    assert settings_of(Capped, {"n_estimators": 10}).pipeline.sampler == DEFAULT_PIPELINE.sampler


def test_a_fallback_step_fits_one_model_on_a_holdout_through_the_validation_of_its_config():
    from tabarena.method.settings import fallback_config
    from tabarena.models._fallbacks import HOLDOUT
    from tabarena.pipeline import Holdout, HoldoutAbove

    class OneFit:
        ag_key, ag_name = "ONEFIT", "OneFit"
        pipeline_elements = {"validation": dataclasses.asdict(ref_of(HoldoutAbove(rows=100_000)))}
        fallbacks = (HOLDOUT,)

    assert settings_of(OneFit, {}).pipeline.validation == HoldoutAbove(rows=100_000)
    config = fallback_config(class_settings(OneFit), {"n_estimators": 10}, 1)
    assert settings_of(OneFit, config).pipeline.validation == Holdout(fraction=0.2)
    # the step replaces the validation a run states for the method, which replaces the method's own
    run = {"validation": DefaultValidation(folds=5)}
    assert settings_of(OneFit, {"n_estimators": 10}, study=run).pipeline.validation == DefaultValidation(folds=5)
    assert settings_of(OneFit, config, study=run).pipeline.validation == Holdout(fraction=0.2)


def test_a_set_key_of_a_fallback_step_changes_the_settings_and_never_reaches_the_model():
    from tabarena.method.settings import fallback_config, split_config
    from tabarena.models._fallbacks import SEQUENTIAL_FOLDS

    class Sequential:
        ag_key, ag_name = "SEQUENTIAL", "Sequential"
        fallbacks = (SEQUENTIAL_FOLDS,)

    config = fallback_config(class_settings(Sequential), {"n_estimators": 10}, 1)
    assert settings_of(Sequential, config).parallel_folds is False
    assert settings_of(Sequential, {"n_estimators": 10}).parallel_folds is True
    assert split_config(config)[0] == {"n_estimators": 10}
    with pytest.raises(ValueError, match="set. keys"):
        settings_of(Sequential, {"set.gpus": 2})
