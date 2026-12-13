"""Tests for the shared evaluation building blocks in ``tabarena.evaluation._eval_common``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tabarena.evaluation._eval_common import init_aux_metric_env, init_caches, subset_label


def test_subset_label_full_and_sorted():
    assert subset_label([]) == "full"
    assert subset_label(["regression"]) == "regression"
    assert subset_label(["b", "a"]) == "a_b"  # sorted + joined


@pytest.fixture
def _isolate_caches():
    """Snapshot + restore the cache state init_caches mutates (HF env, OpenML root, holder)."""
    import openml

    from tabarena.loaders import set_tabarena_cache_root

    saved_hf = os.environ.get("HF_HOME")
    saved_openml_root = openml.config._root_cache_directory
    try:
        yield
    finally:
        if saved_hf is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = saved_hf
        openml.config.set_root_cache_directory(str(saved_openml_root))
        set_tabarena_cache_root(None)


@pytest.mark.usefixtures("_isolate_caches")
def test_init_caches_delegates_to_cache_config(tmp_path):
    import openml

    from tabarena.loaders import get_tabarena_cache_root

    os.environ.pop("HF_HOME", None)
    init_caches(
        tabarena_cache_path=str(tmp_path / "tab"),
        openml_cache_path=str(tmp_path / "openml"),
        huggingface_cache_path=str(tmp_path / "hf"),
    )
    assert get_tabarena_cache_root() == tmp_path / "tab"
    assert Path(openml.config._root_cache_directory) == tmp_path / "openml"
    assert os.environ["HF_HOME"] == str(tmp_path / "hf")


@pytest.mark.usefixtures("_isolate_caches")
def test_init_caches_two_arg_call_leaves_huggingface_untouched(tmp_path):
    # Backward compatibility: the historical two-positional-arg call must still work and not
    # introduce an HF_HOME (huggingface_cache_path defaults to None).
    os.environ.pop("HF_HOME", None)
    init_caches(str(tmp_path / "tab"), str(tmp_path / "openml"))
    assert "HF_HOME" not in os.environ


def test_init_aux_metric_env_sets_and_clears():
    from tabarena.utils.aux_metric import AUX_METRIC_ENV_VAR

    original = os.environ.get(AUX_METRIC_ENV_VAR)
    try:
        init_aux_metric_env({"binary": "balanced_accuracy", "regression": "r2"})
        assert AUX_METRIC_ENV_VAR in os.environ
        assert "balanced_accuracy" in os.environ[AUX_METRIC_ENV_VAR]

        init_aux_metric_env(None)
        assert AUX_METRIC_ENV_VAR not in os.environ
    finally:
        if original is None:
            os.environ.pop(AUX_METRIC_ENV_VAR, None)
        else:
            os.environ[AUX_METRIC_ENV_VAR] = original


def test_eval_names_resolve_a_registered_system():
    """``EvalMethod("<system>")`` needs no ``ag_name_override``: systems resolve through their registry."""
    from tabarena.evaluation._eval_common import resolve_ag_name, resolve_display_name
    from tabarena.systems import get_system_registry

    info = get_system_registry()["TabFM+"]
    assert resolve_ag_name("TabFM+") == info.config_generator.name
    assert resolve_display_name("TabFM+", result_suffix=" [Rerun]") == f"{info.method_metadata.display_name} [Rerun]"


def test_eval_names_still_fail_for_unknown_methods():
    from tabarena.evaluation._eval_common import resolve_ag_name, resolve_display_name

    with pytest.raises(ValueError):
        resolve_ag_name("NoSuchMethod")
    with pytest.raises(ValueError):
        resolve_display_name("NoSuchMethod")
    assert resolve_display_name("NoSuchMethod", ag_name_override="X") is None


def test_a_system_is_renamed_to_its_display_name(monkeypatch, tmp_path):
    """A system's raw rows carry its config name; post-processing renames them to the display name."""
    from tabarena.evaluation import EvalMethod
    from tabarena.evaluation._eval_common import MethodArtifact, is_system, post_process_to_results
    from tabarena.legacy.end_to_end import EndToEnd, EndToEndResults

    assert is_system("TabFM+")
    assert not is_system("NoSuchMethod")
    assert EvalMethod("TabFM+").is_system

    calls = []
    monkeypatch.setattr(EndToEnd, "from_path_raw", classmethod(lambda cls, **kwargs: calls.append(kwargs)))
    monkeypatch.setattr(EndToEndResults, "from_cache", classmethod(lambda cls, methods: EndToEndResults([])))
    artifacts = [
        MethodArtifact(ag_name="Sys_c1", path_raw=tmp_path, suite="run", display_name="Sys (fast)", system=True),
        MethodArtifact(ag_name="Model", path_raw=tmp_path, suite="run", display_name="Model"),
    ]
    post_process_to_results(artifacts)
    assert [c["name"] for c in calls] == ["Sys (fast)", None]  # a model's configs keep their own names


def test_a_system_run_is_marked_as_a_system(monkeypatch, tmp_path):
    """Raw results record a system as a plain CPU baseline; the eval takes class, tags and compute from the registry."""
    from types import SimpleNamespace

    from tabarena.evaluation._eval_common import MethodArtifact, post_process_to_results
    from tabarena.legacy.end_to_end import EndToEnd, EndToEndResults
    from tabarena.models._method_metadata import MethodMetadata

    def from_cache(cls, methods):
        metadata = [MethodMetadata.baseline(method=method, suite=suite, compute="cpu") for method, suite in methods]
        return SimpleNamespace(method_results_lst=[SimpleNamespace(method_metadata=mm) for mm in metadata])

    monkeypatch.setattr(EndToEnd, "from_path_raw", classmethod(lambda cls, **kwargs: None))
    monkeypatch.setattr(EndToEndResults, "from_cache", classmethod(from_cache))
    artifacts = [
        MethodArtifact(ag_name="Chakra-Tab", path_raw=tmp_path, suite="run", display_name="Chakra-Tab", system=True),
        MethodArtifact(ag_name="Model", path_raw=tmp_path, suite="run", display_name="Model"),
    ]
    system, model = (r.method_metadata for r in post_process_to_results(artifacts).method_results_lst)
    assert (system.method_class, system.tags, system.compute) == ("system", ("closed-source-api",), "gpu")
    assert (model.method_class, model.tags, model.compute) == ("model", (), "cpu")


def test_a_config_system_run_is_reported_as_its_tuned_ensemble_system_row(monkeypatch, tmp_path):
    """A config-system runs config by config as a model; the eval marks it a system and reports its T+E rows."""
    from types import SimpleNamespace

    import pandas as pd

    import tabarena.models as models_module
    from tabarena.evaluation._eval_common import MethodArtifact, post_process_to_results
    from tabarena.legacy.end_to_end import EndToEnd, EndToEndResults
    from tabarena.legacy.end_to_end.method_results import MethodResults
    from tabarena.models._method_metadata import MethodMetadata

    registered = MethodMetadata.config_system(
        method="Port", suite="s", ag_key="TA-PORT", name="Port-FTE", compute="gpu", tags=("closed-source-api",)
    )
    registry = {"Port": SimpleNamespace(model_cls=SimpleNamespace(ag_name="Port"), method_metadata=registered)}
    monkeypatch.setattr(models_module, "get_model_registry", lambda: registry)
    hpo_results = pd.DataFrame(
        {
            "dataset": "d",
            "fold": 0,
            "method": ["TA-PORT (default)", "TA-PORT (tuned)", "TA-PORT (tuned + ensemble)"],
            "metric_error": [0.3, 0.2, 0.1],
            "method_type": ["config", "hpo", "hpo"],
            "method_subtype": ["default", "tuned", "tuned_ensemble"],
            "config_type": "TA-PORT",
            "ta_name": "Port",
            "ta_suite": "run",
        }
    )

    def from_cache(cls, methods):
        lst = [
            MethodResults(
                MethodMetadata.config(method=method, suite=suite, ag_key="TA-PORT", can_hpo=can_hpo),
                model_results=pd.DataFrame(),
                hpo_results=hpo_results,
            )
            for (method, suite), can_hpo in zip(methods, (True, False), strict=True)
        ]
        return SimpleNamespace(method_results_lst=lst)

    monkeypatch.setattr(EndToEnd, "from_path_raw", classmethod(lambda cls, **kwargs: None))
    monkeypatch.setattr(EndToEndResults, "from_cache", classmethod(from_cache))
    artifacts = [
        MethodArtifact(ag_name="Port", path_raw=tmp_path, suite="run", display_name="Port-FTE"),
        MethodArtifact(ag_name="Port", path_raw=tmp_path, suite="smoke", display_name="Port-FTE"),
    ]
    full, smoke = post_process_to_results(artifacts).method_results_lst
    assert (full.method_metadata.method_class, full.method_metadata.tags) == ("system", ("closed-source-api",))
    assert full.get_results()[["method", "method_type"]].values.tolist() == [["Port-FTE", "baseline"]]
    # A one-config run (a smoke fit) has no tuned + ensemble result and stays a model.
    assert smoke.method_metadata.method_class == "model"


def test_a_system_run_evaluated_by_config_name_resolves_to_its_system():
    """A run named after a system's config (``<generator>_c1``) gets that system's registry entry."""
    from tabarena.evaluation._eval_common import _system_info_of_run
    from tabarena.systems import get_system_registry

    info = get_system_registry()["Chakra-Tab"]
    generator = info.config_generator.name
    for name in ("Chakra-Tab", generator, f"{generator}_c1", f"{generator}_c12_default"):
        assert _system_info_of_run(name) is info
    for name in (f"{generator}_c", f"{generator}_cx", f"{generator}-KV_c1", "NoSuchSystem_c1"):
        assert _system_info_of_run(name) is None


def test_a_system_that_fits_at_predict_has_its_prediction_call_charged_to_the_train_time(monkeypatch, tmp_path):
    """A registry entry with ``fits_at_predict`` reaches the run's results the way loading a hosted method applies it:
    the prediction call is added to the train time, once.
    """
    from types import SimpleNamespace

    import pandas as pd

    from tabarena.evaluation import _eval_common
    from tabarena.evaluation._eval_common import MethodArtifact, post_process_to_results
    from tabarena.legacy.end_to_end import EndToEnd, EndToEndResults
    from tabarena.models._method_metadata import MethodMetadata

    raw = pd.DataFrame({"time_train_s": [1.0, 2.0], "time_infer_s": [10.0, 20.0]})

    def from_cache(cls, methods):
        return SimpleNamespace(
            method_results_lst=[
                SimpleNamespace(
                    method_metadata=MethodMetadata.baseline(method=method, suite=suite),
                    model_results=raw.copy(),
                    hpo_results=None,
                )
                for method, suite in methods
            ],
        )

    fits_at_predict = {"SysAtPredict": True, "SysAtFit": False}
    monkeypatch.setattr(
        _eval_common,
        "_system_info",
        lambda name: SimpleNamespace(
            method_metadata=SimpleNamespace(tags=(), compute="gpu", fits_at_predict=fits_at_predict[name]),
        ),
    )
    monkeypatch.setattr(EndToEnd, "from_path_raw", classmethod(lambda cls, **kwargs: None))
    monkeypatch.setattr(EndToEndResults, "from_cache", classmethod(from_cache))
    artifacts = [MethodArtifact(ag_name=name, path_raw=tmp_path, suite="run", system=True) for name in fits_at_predict]

    at_predict, at_fit = post_process_to_results(artifacts).method_results_lst
    assert at_predict.method_metadata.fits_at_predict
    assert at_predict.model_results["time_train_s"].tolist() == [11.0, 22.0]
    assert at_predict.model_results["time_infer_s"].tolist() == [10.0, 20.0]
    assert not at_fit.method_metadata.fits_at_predict
    assert at_fit.model_results["time_train_s"].tolist() == [1.0, 2.0]
