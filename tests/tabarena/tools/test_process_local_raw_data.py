"""Tests for `tabarena.tools.process_local_raw_data`: the metadata verification and what processing forwards.

The raw scan is replaced by a hand-built ``inferred`` dict (the output of ``_infer_from_raw``), so
these exercise the comparison rows, how ``verify_method_metadata`` gates on them, and the arguments
``process_methods`` passes on to ``EndToEnd.from_path_raw``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tabarena.legacy.benchmark.validation_protocol import (
    BEYONDARENA_VALIDATION_PROTOCOL,
    TABARENA_V0PT1_VALIDATION_PROTOCOL,
)
from tabarena.models._method_metadata import MethodMetadata
from tabarena.tools.process_local_raw_data import (
    RawMethod,
    _api_version_splits,
    _compare_with_provided_metadata,
    _comparison_rows,
    _fold_histogram,
    _print_method_metadata_snippet,
    verify_method_metadata,
)

_POST_RENAME_DEFAULT = "Dummy_c1_default_BAG_L1"


def _inferred(**overrides) -> dict:
    """What a single-config GPU run of ``TA-Dummy`` infers to (raw ``TA-`` prefix, ``_default`` infix)."""
    inferred = {
        "inferred_method": "TA-Dummy",
        "inferred_method_type": "config",
        "inferred_compute": "gpu",
        "inferred_ag_key": "TA-DUMMY",
        "inferred_can_hpo": False,
        "is_bag_any": False,
        "inferred_config_default": "TA-Dummy_c1_default_BAG_L1",
        "validation_protocol_keys": ["8x1"],
        "inferred_validation_protocol": "8x1",
        "validation_flavours": ["bagged"],
        "fold_histogram": [("8x1", 3)],
    }
    inferred.update(overrides)
    return inferred


def _raw_method(**kwargs) -> RawMethod:
    defaults = dict(
        method="Dummy",
        suite="dummy-suite",
        ag_key="TA-DUMMY",
        model_key="DUMMY",
        compute="gpu",
        can_hpo=False,
        is_bag=False,
        validation_protocol="8x1",
    )
    defaults.update(kwargs)
    return RawMethod(path_raw="/raw", method_metadata=MethodMetadata.config(**defaults))


def _rows(method: RawMethod) -> dict[str, tuple]:
    return {
        field: (inferred, provided, severity)
        for field, inferred, provided, severity in _comparison_rows(method, _inferred())
    }


class TestConfigDefaultRow:
    def test_declared_is_checked_post_rename(self):
        row = _rows(_raw_method(config_default=_POST_RENAME_DEFAULT))["config_default"]
        assert row == (_POST_RENAME_DEFAULT, _POST_RENAME_DEFAULT, "error")

    def test_undeclared_is_informational(self):
        """A single-config method may leave the field unset; the row is shown but never gates."""
        assert _rows(_raw_method())["config_default"] == (_POST_RENAME_DEFAULT, None, "info")

    def test_raw_prefix_rows_never_gate(self):
        rows = _rows(_raw_method(config_default=_POST_RENAME_DEFAULT))
        assert rows["method"] == ("TA-Dummy", "Dummy", "warn")
        assert rows["model_key"] == ("TA-DUMMY", "DUMMY", "info")


class TestVerifyMethodMetadata:
    def test_declared_match_passes(self, capsys):
        verify_method_metadata(_raw_method(config_default=_POST_RENAME_DEFAULT), inferred=_inferred())
        out = capsys.readouterr().out
        assert "[verify] OK" in out
        # The raw `TA-` prefix on `method` is reported, never fatal.
        assert "WARNING" in out and "method: inferred='TA-Dummy'" in out

    def test_declared_mismatch_raises(self):
        with pytest.raises(ValueError, match="config_default"):
            verify_method_metadata(_raw_method(config_default="Dummy_c1_BAG_L1"), inferred=_inferred())

    def test_undeclared_passes(self, capsys):
        verify_method_metadata(_raw_method(), inferred=_inferred())
        assert "[verify] OK" in capsys.readouterr().out

    def test_inspect_table_labels_undeclared(self, capsys):
        _compare_with_provided_metadata(_raw_method(), _inferred())
        out = capsys.readouterr().out
        assert "not declared (resolved from the processed repo" in out
        assert "All checked fields match" in out


class TestValidationProtocolRow:
    """The recorded protocol must be declared: a raw run with a record fails unless `info.py` says so."""

    def test_declared_match_passes(self, capsys):
        verify_method_metadata(_raw_method(config_default=_POST_RENAME_DEFAULT), inferred=_inferred())
        assert "[verify] OK" in capsys.readouterr().out

    def test_undeclared_with_a_record_fails(self):
        with pytest.raises(ValueError, match="validation_protocol: inferred='8x1' .* provided=None"):
            verify_method_metadata(_raw_method(validation_protocol=None), inferred=_inferred())

    def test_a_wrong_declaration_fails(self):
        with pytest.raises(ValueError, match="validation_protocol"):
            verify_method_metadata(_raw_method(validation_protocol="3x1"), inferred=_inferred())

    def test_legacy_raw_without_record_passes_undeclared(self, capsys):
        legacy = _inferred(validation_protocol_keys=[], inferred_validation_protocol=None, fold_histogram=[])
        verify_method_metadata(_raw_method(validation_protocol=None), inferred=legacy)
        assert "[verify] OK" in capsys.readouterr().out

    def test_row_applies_to_baselines_too(self):
        method = RawMethod(
            path_raw="/raw",
            method_metadata=MethodMetadata.baseline(method="B", suite="s", compute="gpu", validation_protocol="8x1"),
        )
        rows = {f: (i, p, sev) for f, i, p, sev in _comparison_rows(method, _inferred(inferred_method_type="baseline"))}
        assert rows["validation_protocol"] == ("8x1", "8x1", "error")

    def test_snippet_declares_the_recorded_protocol(self, capsys):
        _print_method_metadata_snippet(_raw_method(), _inferred())
        out = capsys.readouterr().out
        assert 'validation_protocol="8x1",' in out

    def test_snippet_omits_the_protocol_for_legacy_raw(self, capsys):
        _print_method_metadata_snippet(_raw_method(), _inferred(inferred_validation_protocol=None))
        assert "validation_protocol" not in capsys.readouterr().out


class TestExpectedValidationProtocol:
    """`--expect-validation-protocol`: the raw results must record the arena's official protocol."""

    def test_matching_expectation_passes(self, capsys):
        verify_method_metadata(
            _raw_method(config_default=_POST_RENAME_DEFAULT),
            inferred=_inferred(),
            expected_validation_protocol=TABARENA_V0PT1_VALIDATION_PROTOCOL,
        )
        assert "[verify] OK" in capsys.readouterr().out

    def test_another_arena_protocol_fails(self):
        with pytest.raises(ValueError, match="cannot be submitted as an official result"):
            verify_method_metadata(
                _raw_method(config_default=_POST_RENAME_DEFAULT),
                inferred=_inferred(),
                expected_validation_protocol=BEYONDARENA_VALIDATION_PROTOCOL,
            )

    def test_a_key_string_is_accepted(self):
        with pytest.raises(ValueError, match="expects '3x1'"):
            verify_method_metadata(
                _raw_method(config_default=_POST_RENAME_DEFAULT),
                inferred=_inferred(),
                expected_validation_protocol="3x1",
            )

    def test_systems_are_exempt(self, capsys):
        method = RawMethod(
            path_raw="/raw",
            method_metadata=MethodMetadata.system(method="Sys", suite="s", compute="gpu"),
        )
        inferred = _inferred(
            inferred_method_type="baseline",
            inferred_method="Sys",
            validation_protocol_keys=["system"],
            inferred_validation_protocol="system",
            validation_flavours=["system"],
            fold_histogram=[],
        )
        verify_method_metadata(
            method, inferred=inferred, expected_validation_protocol=TABARENA_V0PT1_VALIDATION_PROTOCOL
        )
        assert "[verify] OK" in capsys.readouterr().out

    def test_legacy_raw_is_not_checked(self, capsys):
        legacy = _inferred(validation_protocol_keys=[], inferred_validation_protocol=None, fold_histogram=[])
        verify_method_metadata(
            _raw_method(validation_protocol=None),
            inferred=legacy,
            expected_validation_protocol=BEYONDARENA_VALIDATION_PROTOCOL,
        )
        assert "[verify] OK" in capsys.readouterr().out


def test_fold_histogram_labels_the_leave_one_out_child():
    import pandas as pd

    info_df = pd.DataFrame(
        {
            "vp_num_bag_folds": [8, 8, 8, None],
            "vp_num_bag_sets": [1, 1, 1, None],
            "vp_child_oof": [False, False, True, None],
        }
    )
    assert _fold_histogram(info_df) == [("8x1", 2), ("8x1 requested; 1 child via use_child_oof", 1)]
    assert _fold_histogram(pd.DataFrame({"is_bag": [True]})) == []


def test_api_system_compute_is_the_providers_and_only_warns(capsys):
    """An API run on a CPU client node infers cpu; the declared provider GPU must not block processing."""
    inferred = _inferred(
        inferred_method_type="baseline",
        inferred_method="Api",
        inferred_compute="cpu",
        validation_protocol_keys=["system"],
        inferred_validation_protocol="system",
        validation_flavours=["system"],
        fold_histogram=[],
    )
    api = RawMethod(
        path_raw="/raw",
        method_metadata=MethodMetadata.system(method="Api", suite="s", compute="gpu", tags=("closed-source-api",)),
    )
    verify_method_metadata(api, inferred=inferred)
    out = capsys.readouterr().out
    assert "[verify] OK" in out
    assert "compute" in out

    local = RawMethod(path_raw="/raw", method_metadata=MethodMetadata.system(method="Api", suite="s", compute="gpu"))
    with pytest.raises(ValueError, match="compute"):
        verify_method_metadata(local, inferred=inferred)


@pytest.mark.parametrize("task_metadata", [None, object()])
def test_processing_forwards_task_metadata(monkeypatch, tmp_path, task_metadata):
    """The task metadata given to `process_methods` reaches `EndToEnd.from_path_raw` unchanged (None: fetch from OpenML)."""
    import tabarena.tools.process_local_raw_data as process_module

    calls: list[dict] = []
    monkeypatch.setattr(process_module, "fetch_raw_result_paths", lambda **kwargs: [])
    monkeypatch.setattr(process_module, "_infer_from_raw", lambda *args, **kwargs: _inferred())
    monkeypatch.setattr(process_module.EndToEnd, "from_path_raw", staticmethod(lambda **kwargs: calls.append(kwargs)))

    method = _raw_method()
    method.path_raw = tmp_path
    process_module.process_methods([method], inspect=False, process=True, backend="native", task_metadata=task_metadata)
    assert len(calls) == 1
    assert calls[0]["task_metadata"] is task_metadata


class TestApiVersion:
    """Processing fails when a run's results come from more than one version of an API."""

    @staticmethod
    def _info_df(versions: list[str | None]) -> pd.DataFrame:
        return pd.DataFrame({"name": [f"d{i}" for i in range(len(versions))], "split_idx": 0, "api_version": versions})

    def test_splits_per_version(self):
        splits = _api_version_splits(self._info_df(["v1", "v1", "v2", None, "v1;v2"]))
        assert splits == {"v1": ["d0/0", "d1/0", "d4/0"], "v2": ["d2/0", "d4/0"]}

    def test_a_local_method_records_none(self):
        assert _api_version_splits(self._info_df([None, None])) == {}
        assert _api_version_splits(pd.DataFrame({"name": ["d0"], "split_idx": [0]})) == {}

    def test_one_version_passes(self, capsys):
        verify_method_metadata(_raw_method(), inferred=_inferred(api_version_splits={"v1": ["d0/0", "d1/0"]}))
        assert "OK" in capsys.readouterr().out

    def test_two_versions_fail_and_name_the_splits(self):
        inferred = _inferred(api_version_splits={"v1": ["d0/0"], "v2": ["d1/0", "d2/0"]})
        with pytest.raises(ValueError, match=r"2 versions of the API.*'v1' served 1 result\(s\): d0/0.*'v2' served 2"):
            verify_method_metadata(_raw_method(), inferred=inferred)

    def test_the_check_can_be_ignored_or_turned_off(self, capsys):
        inferred = _inferred(api_version_splits={"v1": ["d0/0"], "v2": ["d1/0"]})
        verify_method_metadata(_raw_method(), inferred=inferred, ignore_mismatch=True)
        assert "api_version" in capsys.readouterr().out
        verify_method_metadata(_raw_method(), inferred=inferred, check_api_version=False)

    def test_an_api_method_with_unrecorded_results_warns(self, capsys):
        inferred = _inferred(api_version_splits={"v1": ["d0/0"]}, n_results_without_api_version=2)
        verify_method_metadata(_raw_method(tags=("closed-source-api",)), inferred=inferred)
        out = capsys.readouterr().out
        assert "WARNING" in out and "2 result(s) record no API version" in out
