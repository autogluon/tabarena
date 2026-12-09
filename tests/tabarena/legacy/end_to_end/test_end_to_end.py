from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tabarena.legacy.benchmark.task.metadata import TaskMetadataCollection
from tabarena.legacy.end_to_end import EndToEnd, MethodResults
from tabarena.legacy.end_to_end._pipeline import (
    filter_file_paths_by_task_metadata,
    reject_legacy_task_metadata,
)
from tabarena.models._method_metadata import MethodMetadata


def _legacy_df() -> pd.DataFrame:
    """A complete legacy frame for dataset d1 / tid 7 (all columns from_legacy_df needs)."""
    return pd.DataFrame(
        {
            "dataset": ["d1"],
            "name": ["d1"],
            "tid": [7],
            "problem_type": ["binary"],
            "n_folds": [1],
            "n_repeats": [1],
            "n_features": [3],
            "n_classes": [2],
            "NumberOfInstances": [10],
            "n_samples_train_per_fold": [6],
            "n_samples_test_per_fold": [4],
            "target_feature": ["t"],
        }
    )


def _grouped_paths(*task_dirs: str) -> dict[str, list[Path]]:
    # Keys are "{task_dir}/{split}" as produced by the real grouping logic.
    return {f"{d}/0": [Path(f"/raw/{d}/0/results.pkl")] for d in task_dirs}


class TestFilterFilePathsByTaskMetadata:
    def test_keeps_matching_tid_drops_others(self):
        coll = TaskMetadataCollection.from_legacy_df(_legacy_df())  # tid 7, slug "d1"
        kept = filter_file_paths_by_task_metadata(_grouped_paths("7", "999"), coll)
        assert set(kept) == {"7/0"}

    def test_keeps_slug_task_dir(self):
        # User/local tasks use the tabarena_task_name slug as the directory, not the int tid.
        coll = TaskMetadataCollection.from_legacy_df(_legacy_df())  # slug "d1"
        kept = filter_file_paths_by_task_metadata(_grouped_paths("d1", "other_slug"), coll)
        assert set(kept) == {"d1/0"}


class TestRejectLegacyTaskMetadata:
    def test_dataframe_rejected(self):
        with pytest.raises(TypeError, match="no longer accepts a legacy"):
            reject_legacy_task_metadata(_legacy_df())

    def test_none_and_collection_ok(self):
        reject_legacy_task_metadata(None)  # auto-infer sentinel
        reject_legacy_task_metadata(TaskMetadataCollection.from_legacy_df(_legacy_df()))


class TestFetchTaskMetadata:
    def test_returns_collection_from_cache(self):
        # tids=[] -> no missing tids -> uses the committed cached metadata (offline), wrapped.
        coll = EndToEnd.fetch_task_metadata(tids=[], verbose=False)
        assert isinstance(coll, TaskMetadataCollection)
        assert len(coll) > 0


def _method_results_for_config(config_default: str, *, method: str = "TA-TabPFN-3") -> MethodResults:
    """A per-task result whose method completed exactly one config (`config_default`).

    Mirrors what ``MethodMetadata.from_raw`` infers for a task whose result set has a single
    config: that lone config becomes ``config_default`` and ``can_hpo`` is False. Real
    model/hpo frames are passed so the constructor never falls back to a disk load.
    """
    method_metadata = MethodMetadata(
        method=method,
        suite=method,
        method_type="config",
        config_default=config_default,
        can_hpo=False,
    )
    df = pd.DataFrame({"method": [config_default], "dataset": ["d"], "fold": [0], "metric_error": [0.1]})
    return MethodResults(method_metadata, model_results=df, hpo_results=df)


class TestConcatPartialResults:
    """Regression for merging per-task results of a partially completed run.

    When different tasks finished different single configs of the same method,
    ``MethodMetadata.from_raw`` infers a different lone ``config_default`` per task. ``concat``
    must treat that disagreement as "multiple configs across tasks" — defer ``config_default``
    to None and mark ``can_hpo`` — instead of raising "Method metadata mismatch".
    """

    def test_differing_single_config_defaults_defer_to_none(self):
        merged = MethodResults.concat(
            [
                _method_results_for_config("TA-TabPFN-3_c5_BAG_L1"),
                _method_results_for_config("TA-TabPFN-3_c2_BAG_L1"),
            ],
        )
        assert merged.method_metadata.config_default is None
        assert merged.method_metadata.can_hpo is True

    def test_order_independent_with_three_tasks(self):
        # A later single-config task must not overwrite the deferred None.
        merged = MethodResults.concat(
            [_method_results_for_config(f"TA-TabPFN-3_c{i}_BAG_L1") for i in (5, 2, 3)],
        )
        assert merged.method_metadata.config_default is None
        assert merged.method_metadata.can_hpo is True

    def test_agreeing_single_config_is_preserved(self):
        # When every task agrees on the same single config, it stays the default.
        merged = MethodResults.concat(
            [
                _method_results_for_config("TA-TabPFN-3_c1_BAG_L1"),
                _method_results_for_config("TA-TabPFN-3_c1_BAG_L1"),
            ],
        )
        assert merged.method_metadata.config_default == "TA-TabPFN-3_c1_BAG_L1"


def _method_results_with_protocol(validation_protocol: str | None) -> MethodResults:
    results = _method_results_for_config("TA-TabPFN-3_c1_BAG_L1")
    results.method_metadata.validation_protocol = validation_protocol
    return results


class TestConcatValidationProtocol:
    """Per-task inference of the validation protocol is reconciled like ``config_default``."""

    def test_agreeing_records_keep_their_key(self):
        merged = MethodResults.concat([_method_results_with_protocol("8x1"), _method_results_with_protocol("8x1")])
        assert merged.method_metadata.validation_protocol == "8x1"

    def test_a_task_without_record_yields_to_a_recorded_one(self):
        merged = MethodResults.concat([_method_results_with_protocol(None), _method_results_with_protocol("8x1")])
        assert merged.method_metadata.validation_protocol == "8x1"
        merged = MethodResults.concat([_method_results_with_protocol("8x1"), _method_results_with_protocol(None)])
        assert merged.method_metadata.validation_protocol == "8x1"

    def test_disagreeing_records_make_the_method_mixed(self):
        merged = MethodResults.concat(
            [
                _method_results_with_protocol("8x1"),
                _method_results_with_protocol("holdout:8x1"),
                _method_results_with_protocol("8x1"),
            ]
        )
        assert merged.method_metadata.validation_protocol == "mixed"
