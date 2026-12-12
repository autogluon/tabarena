from __future__ import annotations

from tabarena.legacy.benchmark.result.raw_loading import recorded_api_versions


def test_a_system_records_its_version_at_the_top_level():
    assert recorded_api_versions({"api_version": "chakra-tab-2026-10", "api_fit_s": 1.0}) == ["chakra-tab-2026-10"]


def test_a_bagged_api_model_records_it_per_child():
    metadata = {
        "info": {
            "children_info": {
                "S1F1": {"api_version": "v4.1"},
                "S1F2": {"api_version": "v4.1"},
                "S1F3": {"api_version": "v4.2"},
            }
        }
    }
    assert recorded_api_versions(metadata) == ["v4.1", "v4.2"]


def test_local_methods_and_missing_values_record_none():
    assert recorded_api_versions({"info": {"children_info": {"S1F1": {"api_version": None}}}}) == []
    assert recorded_api_versions(None) == []
    assert recorded_api_versions({"hyperparameters": {"n_estimators": 4}}) == []


def test_lists_are_searched_and_the_depth_is_bounded():
    assert recorded_api_versions({"api_calls": [{"api_version": 3}]}) == ["3"]
    deep = {"a": {"b": {"c": {"api_version": "v1"}}}}
    assert recorded_api_versions(deep, max_depth=2) == []
