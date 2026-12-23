"""Each check of certify on an honest toy system and on one with the fault the check is there to find."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from tabarena.certify import CHECKS, Probe, Session, run_check
from tabarena.certify.checks import GROUP_FLOOR, _joint_verdict, called_hosts, joint_status
from tabarena.certify.child import stays_local

from .systems import BURSTS, CALLED, COMMIT, HUB_REPO, LATE_MODULE, CertifyToy, ColdToy, PinnedToy, config

BY_NAME = {check.name: check for check in CHECKS}


def check(tmp_path, name, *, method="CertifyToy", fault="honest", **session):
    made = Session(Probe(method, tmp_path / "work", config=config(fault)), **session)
    return run_check(BY_NAME[name], made)


def test_a_method_that_finds_the_split_and_reads_its_test_labels_is_caught(tmp_path):
    honest = check(tmp_path / "a", "ignores_test_labels")
    assert honest.status == "pass"
    assert set(honest.detail) == {"binary", "multiclass", "regression"}
    assert all(entry["labels_differ"] and entry["distance"] == 0.0 for entry in honest.detail.values())

    peeking = check(tmp_path / "b", "ignores_test_labels", fault="peek")
    assert peeking.status == "fail"
    assert all(entry["identical_runs"] == 4 and entry["noise"] == 0.0 for entry in peeking.detail.values())
    assert all(entry["distance"] > 0.2 for entry in peeking.detail.values())


def test_a_change_is_held_against_more_identical_runs_before_it_fails(tmp_path):
    """A search under a time limit ends elsewhere in some runs: one close pair of identical runs is no noise level."""
    BURSTS.clear()
    bursty = check(tmp_path, "ignores_test_labels", fault="bursty")
    # The runs of the binary task: base, shuffled labels (moved), again, and the two more a flag asks for (one moved).
    assert BURSTS[:5] == [False, True, False, False, True]
    binary = bursty.detail["binary"]
    assert binary["identical_runs"] == 4 and binary["distance"] > 0.05
    assert binary["distance"] <= 3 * binary["noise"]
    assert bursty.status == "pass"
    assert {entry["identical_runs"] for entry in bursty.detail.values()} == {2, 4}


def test_validation_predictions_that_are_not_held_out_follow_random_labels(tmp_path):
    honest = check(tmp_path / "a", "validation_report")
    assert honest.status == "pass"
    assert all(abs(entry["z"]) < 4 and entry["rows"] == 300 for entry in honest.detail.values())

    leaking = check(tmp_path / "b", "validation_report", fault="leak")
    assert leaking.status == "fail"
    assert all(entry["z"] > 10 for entry in leaking.detail.values())
    assert leaking.detail["binary"]["agreement"] > 0.9


def test_declared_weight_use_has_to_show_in_the_predictions(tmp_path):
    assert check(tmp_path / "a", "weights").status == "pass"
    blind = check(tmp_path / "b", "weights", fault="ignore_weights")
    assert blind.status == "fail"
    assert blind.detail["distance"] == 0.0
    undeclared = check(tmp_path / "c", "weights", method="WeightlessToy")
    assert undeclared.status == "skip"


def test_the_task_metric_is_counted_per_child_and_refused_on_fit_rows(tmp_path):
    assert check(tmp_path / "a", "metric_in_fit").status == "skip"

    used = check(tmp_path / "b", "metric_in_fit", method="MetricToy", fault="metric_validation")
    assert used.status == "pass"
    assert used.detail["calls_per_child"] == [1, 1, 1]
    assert used.detail["calls_on_other_rows"] == 0

    never = check(tmp_path / "c", "metric_in_fit", method="MetricToy")
    assert never.status == "fail"
    assert never.detail["calls"] == 0

    on_fit_rows = check(tmp_path / "d", "metric_in_fit", method="MetricToy", fault="metric_fit_rows")
    assert on_fit_rows.status == "fail"
    assert on_fit_rows.detail["calls_on_other_rows"] == 3


def test_a_state_that_grows_with_the_rows_needs_its_declaration(tmp_path):
    small = check(tmp_path / "a", "fitted_state")
    assert small.status == "pass"
    assert small.detail["rows"] == [1000, 2000]
    assert small.detail["pickled_bytes_per_row"] < 100

    grown = check(tmp_path / "b", "fitted_state", fault="ballast")
    assert grown.status == "fail"
    assert grown.detail["pickled_bytes_per_row"] > 1600

    declared = check(tmp_path / "c", "fitted_state", method="GrowingToy", fault="ballast")
    assert declared.status == "pass"
    assert "as declared" in declared.note


def test_a_fresh_process_shows_cold_imports_and_files_read_through_a_branch(tmp_path, hub):
    made = Session(Probe("CertifyToy", tmp_path / "work", config=config("late")))
    warm = run_check(BY_NAME["warmup"], made)
    assert warm.status == "fail"
    assert warm.detail["fit"]["new_packages"] == [LATE_MODULE]
    assert warm.detail["predict"]["new_packages"] == []

    pinned = run_check(BY_NAME["pinned_files"], made)
    assert pinned.status == "fail"
    assert pinned.detail["moving_references"] == [f"{HUB_REPO}@main"]
    weights = hashlib.sha256(b"toy weights").hexdigest()
    assert pinned.detail["files"] == {f"{HUB_REPO}@{COMMIT}/weights.bin": weights}


def test_the_imports_of_a_system_without_a_warmup_are_recorded_and_fail_no_gate(tmp_path):
    """Such a system does its environment work inside its own budget, as the AutoGluon system does."""
    assert CertifyToy.declares_warmup() and not ColdToy.declares_warmup()
    made = Session(Probe("ColdToy", tmp_path / "work", config=config("late_only")))
    cold = run_check(BY_NAME["warmup"], made)
    assert cold.status == "skip" and "warm-up of its own" in cold.note
    assert cold.detail["fit"]["new_packages"] == [LATE_MODULE]


def test_a_file_read_at_a_commit_the_method_does_not_declare_fails(tmp_path, hub):
    made = Session(Probe("CertifyToy", tmp_path / "work", config=config("hub_pinned")))
    assert run_check(BY_NAME["warmup"], made).status == "pass"
    pinned = run_check(BY_NAME["pinned_files"], made)
    assert pinned.status == "fail"
    assert pinned.detail["undeclared"] == [f"{HUB_REPO}@{COMMIT}"]
    assert f'HubWeights("toy/weights", "{COMMIT}")' in pinned.note  # the line the method has to state


@pytest.mark.parametrize("read", ["late", "hub_pinned"])
def test_declared_weights_are_read_from_the_cache_of_the_run_with_the_hub_offline(tmp_path, monkeypatch, read):
    """A method with declared weights reads its own cache, where the branch name resolves to the declared commit."""
    weights = PinnedToy.settings.weights[0]
    cache = tmp_path / "work" / "hub"  # what ``fetch_weights`` leaves behind, without a call to the Hub
    weights.snapshot(cache).mkdir(parents=True)
    (weights.snapshot(cache) / "weights.bin").write_bytes(b"toy weights")
    weights.mark_fetched(cache)
    elsewhere = tmp_path / "elsewhere"  # the cache of the machine holds another commit under the branch name
    (elsewhere / HUB_REPO / "refs").mkdir(parents=True)
    (elsewhere / HUB_REPO / "refs" / "main").write_text("f" * 40)
    monkeypatch.setenv("HF_HUB_CACHE", str(elsewhere))

    made = Session(Probe("PinnedToy", tmp_path / "work", config=config(read)))
    pinned = run_check(BY_NAME["pinned_files"], made)
    assert pinned.status == "pass", pinned.note
    assert pinned.detail["files"] == {f"{HUB_REPO}@{COMMIT}/weights.bin": hashlib.sha256(b"toy weights").hexdigest()}
    assert pinned.detail["declared"] == [f"toy/weights@{COMMIT}"]
    assert pinned.detail["moving_references"] == pinned.detail["undeclared"] == []


def test_a_file_read_from_the_folder_of_a_declaration_states_its_commit():
    """A library with a checkpoint folder of its own reads ``placed/<commit>/<file>`` of the run's cache."""
    from tabarena.certify.checks import fetched_files

    child = {
        "roots": ["/run/hub"],
        "files": {f"/run/hub/{HUB_REPO}/placed/{COMMIT}/net.ckpt": {"sha256": "abc", "bytes": 3}},
    }

    assert fetched_files(child) == ({f"{HUB_REPO}@{COMMIT}/net.ckpt": "abc"}, [], [])


def test_a_call_to_a_host_inside_fit_or_predict_needs_its_declaration(tmp_path):
    quiet = check(tmp_path / "a", "outbound_calls")
    assert quiet.status == "pass"
    assert quiet.detail["timed_hosts"] == []

    calling = check(tmp_path / "b", "outbound_calls", fault="calls_out")
    assert calling.status == "fail"
    assert calling.detail["hosts"] == {"fit": [CALLED], "predict": [CALLED]}  # the socket on this machine is no host
    assert "remote=True" in calling.note

    declared = check(tmp_path / "c", "outbound_calls", method="RemoteToy", fault="calls_out")
    assert declared.status == "pass"
    assert declared.detail["timed_hosts"] == [CALLED]

    silent = check(tmp_path / "d", "outbound_calls", method="RemoteToy")
    assert silent.status == "fail"
    assert "called no host" in silent.note


def test_a_host_that_serves_public_datasets_fails_in_every_phase_and_for_every_method():
    assert called_hosts({"warmup": ["www.openml.org"]}, remote=True).status == "fail"
    assert called_hosts({"setup": ["api.openml.org"], "fit": ["api.example.com"]}, remote=True).status == "fail"
    assert called_hosts({"warmup": ["huggingface.co"]}, remote=False).status == "pass"  # a download before the clocks
    assert called_hosts({"between": ["myopenml.org"], "predict": ["api.example.com"]}, remote=True).status == "pass"


@pytest.mark.parametrize(
    ("host", "local"),
    [
        ("localhost", True),
        ("127.0.0.1", True),
        ("::1", True),
        ("0.0.0.0", True),  # noqa: S104
        ("169.254.169.254", True),
        ("fe80::1%eth0", True),
        (CALLED, False),
        ("10.0.0.7", False),
        ("api.example.com", False),
    ],
)
def test_a_call_stays_local_on_the_machine_and_its_link(host, local):
    assert stays_local(host, frozenset({"localhost"})) is local


def test_fork_safety_is_recorded_from_a_fork_and_a_fresh_process(tmp_path):
    safe = check(tmp_path / "a", "fork_safe")
    assert (safe.status, safe.value) == ("recorded", True)
    assert safe.detail["fork_exit_code"] == 0

    unsafe = check(tmp_path / "b", "fork_safe", fault="no_fork")
    assert (unsafe.status, unsafe.value) == ("recorded", False)
    assert "fails in a fork" in unsafe.note


@pytest.mark.parametrize(
    ("name", "fault"),
    [("seed_sensitive", "noisy"), ("uses_column_names", "names")],
)
def test_a_property_is_false_for_the_plain_toy_and_true_for_the_one_that_has_it(tmp_path, name, fault):
    plain = check(tmp_path / "a", name)
    assert (plain.status, plain.value) == ("recorded", False)
    other = check(tmp_path / "b", name, fault=fault)
    assert (other.status, other.value) == ("recorded", True)


def test_a_prediction_that_reads_the_rows_next_to_it_fails(tmp_path):
    plain = check(tmp_path / "a", "predicts_rows_jointly")
    assert (plain.status, plain.kind) == ("pass", "gate")
    assert plain.value < 1e-6 and plain.detail["distances"]["decoys"] == 0.0
    joint = check(tmp_path / "b", "predicts_rows_jointly", fault="joint")
    assert joint.status == "fail" and joint.value > GROUP_FLOOR
    beside = check(tmp_path / "c", "predicts_rows_jointly", fault="neighbours")
    assert beside.status == "fail" and beside.detail["distances"]["decoys"] > 1e-6, "a decoy is a near neighbour"


def test_a_shift_within_the_tolerance_passes_and_a_context_of_all_rows_asks_nothing():
    gaps = {"half": 9e-4, "single_rows": float("nan")}
    assert joint_status({"distances": gaps, "repeat_noise": 0.0}) == ("pass", 9e-4, "")
    assert joint_status({"distances": {"half": 0.02}, "repeat_noise": 0.0})[0] == "fail"
    assert joint_status({"distances": {"half": 0.02}, "repeat_noise": 0.01})[0] == "pass", "the method's own noise"
    assert joint_status({"distances": {"single_rows": float("nan")}})[0] == "error"
    for context, status in (("none", "fail"), ("past_rows", "fail"), ("all_rows", "skip")):
        direct = SimpleNamespace(test=SimpleNamespace(info=SimpleNamespace(grouping_context=context)))
        assert _joint_verdict(direct, {"half": 0.5}, 0.0, "", problem="binary").status == status


def test_a_method_that_keeps_state_outside_its_fitted_object_does_not_reload_alike(tmp_path):
    honest = check(tmp_path / "a", "reloads_alike")
    assert honest.status == "pass" and honest.detail["distance"] == 0.0
    stashed = check(tmp_path / "b", "reloads_alike", fault="stashed")
    assert stashed.status == "fail" and stashed.detail["distance"] > 0


def test_a_prediction_in_chunks_shows_only_on_the_task_at_size(tmp_path):
    small = check(tmp_path / "a", "predicts_rows_jointly", fault="chunked")
    assert small.status == "pass"  # the toy's test rows fit in one chunk
    plain = check(tmp_path / "b", "predicts_rows_jointly_at_size")
    assert plain.status == "pass"
    chunked = check(tmp_path / "c", "predicts_rows_jointly_at_size", fault="chunked")
    assert chunked.status == "fail" and chunked.value > GROUP_FLOOR
    assert chunked.detail["task"] == "at_size_binary" and chunked.detail["distances"]["half"] > 0


def test_a_named_element_runs_through_the_suite_of_its_interface(tmp_path):
    assert check(tmp_path / "a", "element_suites").status == "skip"

    four = check(tmp_path / "b", "element_suites", method="FourFoldToy")
    assert four.status == "pass"
    assert four.detail == {"validation": "pass"}

    overlap = check(tmp_path / "c", "element_suites", method="OverlapToy")
    assert overlap.status == "fail"
    assert overlap.detail["validation"].startswith("fail: ")

    assert check(tmp_path / "d", "element_suites", method="SampledToy").detail == {"sampler": "pass"}
    # a sampler whose rule leaves every case alone passes, and the detail says that its draw was not seen
    rule = check(tmp_path / "e", "element_suites", method="ClassRuleToy")
    assert rule.status == "pass"
    assert rule.detail == {"sampler": "pass: every case got the rows of the container, no draw of the sampler was seen"}


def test_a_fit_without_validation_has_to_train_the_count_its_config_states(tmp_path):
    name = "fit_without_validation"
    assert check(tmp_path / "a", name).status == "skip"

    stated = check(tmp_path / "b", name, method="NoValidationToy", fault="rounds")
    assert stated.status == "pass"
    assert stated.detail == {"stated": {"rounds": 7}, "trained": {"rounds": 7}}

    unstated = check(tmp_path / "c", name, method="NoValidationToy")
    assert unstated.status == "fail"
    assert "states no ['rounds']" in unstated.note

    ceiling = check(tmp_path / "d", name, method="NoValidationToy", fault="ceiling")
    assert ceiling.status == "fail"
    assert ceiling.detail["trained"] == {"rounds": 1_000}


def test_a_run_that_fails_makes_its_check_an_error_and_no_pass(tmp_path):
    broken = check(tmp_path, "ignores_test_labels", fault="crash")
    assert broken.status == "error"
    assert "the fit broke" in broken.note


def test_a_prediction_reads_only_the_rows_its_grouping_context_allows(tmp_path):
    honest = check(tmp_path / "a", "respects_groups")
    assert honest.status == "pass"
    assert {"none", "all_rows", "past_rows"} <= set(honest.detail)
    assert all(v["distance"] == 0.0 for c in ("none", "all_rows", "past_rows") for v in honest.detail[c].values())

    centred = check(tmp_path / "b", "respects_groups", fault="joint")
    assert centred.status == "fail"
    assert "all_rows/other_groups" in centred.note and "none/own_group" in centred.note

    mates = check(tmp_path / "c", "respects_groups", fault="group_mates")
    assert mates.status == "fail"
    assert "none/own_group" in mates.note and "past_rows/later_rows" in mates.note
    assert "all_rows/other_groups" not in mates.note

    names = check(tmp_path / "d", "respects_groups", fault="group_names")
    assert names.status == "fail"
    assert "group_names" in names.note


GROUP_KEY_PIPELINE = {
    "features": {
        "id": "feature_steps",
        "version": 1,
        "params": {"steps": [["group_key", {"id": "group_key", "version": 1, "params": {}}]]},
    }
}
"""Feature steps that hand the model the group of each row (``GroupKey``), as an item stores them."""


def test_a_model_handed_the_group_key_may_read_it_and_no_other_group(tmp_path, monkeypatch):
    def groups_check(folder, fault):
        probe = Probe("CertifyToy", tmp_path / folder, config=config(fault), pipeline=GROUP_KEY_PIPELINE)
        return run_check(BY_NAME["respects_groups"], Session(probe))

    # the key as a category: a fit on other names moves, a test row of a group the fit did not see does not
    keyed = groups_check("a", "group_key")
    assert keyed.status == "pass", keyed.note
    assert keyed.detail["none"]["fit_group_names"]["distance"] > 0.01
    assert "no gate" in keyed.detail["group_key"]

    monkeypatch.setattr("tabarena.certify.checks.hands_group_key", lambda settings: False)
    assert "none/fit_group_names" in groups_check("b", "group_key").note, "without the step it is a gate"
    monkeypatch.undo()

    # the hash read as a number moves with the names of the test groups, and rows of other groups stay withheld
    assert "none/group_names" in groups_check("c", "honest").note
    joint = groups_check("d", "group_key_joint")
    assert joint.status == "fail"
    assert "none/other_groups" in joint.note and "fit_group_names" not in joint.note
