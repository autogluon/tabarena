from __future__ import annotations

import dataclasses

import pytest

from tabarena.method.settings import MethodSettings, class_settings, declared_pipeline, settings_of
from tabarena.pipeline import DEFAULT_PIPELINE, StratifiedSubsample, ref_of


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
