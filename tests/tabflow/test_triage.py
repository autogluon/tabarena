"""The triage worklist: failures by signature, decisions kept, the gate on open entries, the rerun batch."""

from __future__ import annotations

import dataclasses

import pytest
import yaml

from tabarena.run import code_sha, lock_hash, record_failure, run_item
from tabarena.run.arrays import TEST_FILE
from tabarena.run.item import RECORD_FILE
from tabarena.run.recorder import STALE_S
from tabflow import RunStore
from tabflow.store import base_key
from tabflow.triage import failures, is_decided, read_worklist, rerun_batch, triage, untriaged
from tests.tabarena.run.helpers import toy_env


def _commit(flow, item, cause: str | None = None) -> None:
    out = flow.tmp / f"out-{item.config}-{item.fold}-{item.attempt}"
    if cause is None:
        run_item(item, env=toy_env(out))
        out = out / "results"
    else:
        record_failure(item, cause, -9, "killed", store=out)
    flow.store.commit(item, out / item.method / item.key)


def _run(flow):
    """Five planned items: one done, two that raise the same way, one killed at its deadline, one preempted."""
    done, raised, raised_too, killed, lost = (
        flow.item(),
        flow.item(5),
        flow.item(5, fold=1),
        flow.item(1),
        flow.item(fold=2),
    )
    batch = flow.batch(done, raised, raised_too, killed, lost)
    for item in (done, raised, raised_too):
        _commit(flow, item)
    _commit(flow, killed, "hard_kill_timeout")
    _commit(flow, lost, "preempted")
    return batch, raised, killed


def test_failures_are_grouped_by_signature_and_a_retried_cause_is_no_failure_yet(flow):
    batch, raised, killed = _run(flow)
    worklists = flow.tmp / "triage"

    written = triage(flow.store, worklists, batch)

    assert sorted(f.item.key for f in failures(flow.store, batch)) == sorted(
        item.key for item in batch.items if item.config in (1, 5)
    )
    assert set(written) == {("ForkToy", "0")}
    entries = yaml.safe_load((worklists / "ForkToy" / "0.yaml").read_text())
    assert [(e["count"], e["exit_cause"], e["stage"]) for e in entries] == [
        (2, "exception", "model"),
        (1, "hard_kill_timeout", "setup"),
    ]
    assert entries[0]["signature"] == flow.store.record(raised).failure.signature
    assert entries[0]["exception"] == "builtins.RuntimeError: the toy was told to fail in fit"
    assert (entries[0]["raised_by"], entries[0]["datasets"], len(entries[0]["items"])) == ("method", 1, 2)
    assert (entries[0]["status"], entries[0]["class"], entries[0]["decided_by"]) == ("open", "", "")
    assert len(untriaged(flow.store, worklists, batch)) == 3


def test_decisions_are_kept_and_decide_what_is_open_and_what_runs_again(flow):
    batch, raised, killed = _run(flow)
    worklists = flow.tmp / "triage"
    triage(flow.store, worklists, batch)
    path = worklists / "ForkToy" / "0.yaml"
    entries = yaml.safe_load(path.read_text())
    entries[0].update(
        {"class": "wrapper_bug", "fix": "guard the empty case", "rerun": "affected", "decided_by": "maintainer"}
    )
    entries[0]["status"] = "fixed_in_version_1"
    entries[1].update({"class": "intrinsic_over_budget", "evidence": "one fit takes 3 h", "status": "unfixable"})
    path.write_text(yaml.safe_dump(entries, sort_keys=False))

    again = triage(flow.store, worklists, batch)["ForkToy", "0"]

    assert again[0]["fix"] == "guard the empty case"
    assert (again[0]["count"], again[1]["status"]) == (2, "unfixable")
    assert is_decided(again[0])
    assert not is_decided(again[1]), "an entry without a name is not decided"
    assert [f.item.key for f in untriaged(flow.store, worklists, batch)] == [killed.key]

    rerun = rerun_batch(flow.store, worklists, batch)
    assert sorted(item.key for item in rerun.items) == sorted(i.retry().key for i in batch.items if i.config == 5)
    assert {item.attempt for item in rerun.items} == {1}, "the attempt after the failed one, so both pack together"
    assert (rerun.lock_hash, rerun.code_sha, rerun.release) == (lock_hash(), code_sha(), batch.release)
    # a second rerun planned from the same run takes the attempts after those the first one planned
    first = RunStore.open(flow.tmp / "rerun-1")
    first.save_batch(rerun)
    second = rerun_batch(flow.store, worklists, batch, earlier=[first])
    assert {item.attempt for item in second.items} == {2} and len(second.items) == len(rerun.items)
    # an item the first rerun finished is not planned again; a later rerun of it that is open counts in its place
    fixed, other = rerun.items
    for name in (RECORD_FILE, TEST_FILE):
        first.storage.create(first.key(fixed, name), b"{}")
    third = rerun_batch(flow.store, worklists, batch, earlier=[first])
    assert [item.key for item in third.items] == [other.retry().key]
    later = RunStore.open(flow.tmp / "rerun-2")
    later.save_batch(dataclasses.replace(rerun, items=(fixed.retry(),)))
    assert len(rerun_batch(flow.store, worklists, batch, earlier=[first, later]).items) == 2
    assert len(rerun_batch(flow.store, worklists, batch, earlier=[later, first]).items) == 2
    # an entry that reruns its whole method reruns what an earlier rerun finished too
    entries[0]["rerun"] = "all"
    path.write_text(yaml.safe_dump(entries, sort_keys=False))
    whole = rerun_batch(flow.store, worklists, batch, earlier=[first])
    assert fixed.method in {item.method for item in whole.items}
    assert base_key(fixed) in {base_key(item) for item in whole.items}
    entries[0]["rerun"] = "affected"
    path.write_text(yaml.safe_dump(entries, sort_keys=False))
    # a fix in the plan itself: the reruns take their limits and their study from a plan of today
    looser = dataclasses.replace(batch.items[0].budget, predict_s=7_200.0)
    planned_today = tuple(
        dataclasses.replace(item, budget=looser, study={"calibration": None}, machine="large") for item in batch.items
    )
    planned_today = tuple(dataclasses.replace(item, preemptible=not item.preemptible) for item in planned_today)
    today = dataclasses.replace(batch, items=planned_today, lock_hash=lock_hash(), code_sha=code_sha())
    replanned = rerun_batch(flow.store, worklists, batch, replanned=today)
    assert [item.key for item in replanned.items] == [item.key for item in rerun.items], "the same attempts"
    assert {(item.budget, item.machine) for item in replanned.items} == {(looser, "large")}
    assert all(item.study == {"calibration": None} for item in replanned.items)
    assert {item.preemptible for item in replanned.items} == {not batch.items[0].preemptible}
    with pytest.raises(ValueError, match="another environment or from other code"):
        rerun_batch(flow.store, worklists, batch, replanned=dataclasses.replace(today, code_sha="older"))
    other_study = tuple(dataclasses.replace(item, study_name="other") for item in planned_today)
    with pytest.raises(ValueError, match="under the study other, and the run under"):
        rerun_batch(flow.store, worklists, batch, replanned=dataclasses.replace(today, items=other_study))
    other_rows = tuple(
        dataclasses.replace(item, study_name="small", test_sample={"max_rows": 10}) for item in planned_today
    )
    in_study = tuple(dataclasses.replace(item, study_name="small") for item in batch.items)
    with pytest.raises(ValueError, match="states the sample {'max_rows': 10} of the test side"):
        rerun_batch(
            flow.store,
            worklists,
            dataclasses.replace(batch, items=in_study),
            replanned=dataclasses.replace(today, items=other_rows),
        )
    only_others = dataclasses.replace(today, items=tuple(item for item in planned_today if item.config != 5))
    with pytest.raises(ValueError, match="lacks ForkToy"):
        rerun_batch(flow.store, worklists, batch, replanned=only_others)
    with pytest.raises(ValueError, match="and the run is of"):
        rerun_batch(flow.store, worklists, batch, replanned=dataclasses.replace(today, release="Other@1"))

    entries = read_worklist(worklists, "ForkToy", "0")
    entries[0]["rerun"] = "all"
    entries[1]["decided_by"] = "maintainer"
    path.write_text(yaml.safe_dump(entries, sort_keys=False))
    assert untriaged(flow.store, worklists, batch) == []
    assert len(rerun_batch(flow.store, worklists, batch).items) == len(batch.items)


def test_an_entry_whose_failures_are_gone_stays_with_a_count_of_zero(flow):
    batch, raised, killed = _run(flow)
    worklists = flow.tmp / "triage"
    triage(flow.store, worklists, batch)
    gone = {"signature": "0123456789ab", "count": 4, "exit_cause": "oom_host", "status": "unfixable", "class": "infra"}
    path = worklists / "ForkToy" / "0.yaml"
    path.write_text(yaml.safe_dump([*yaml.safe_load(path.read_text()), gone], sort_keys=False))

    entries = triage(flow.store, worklists, batch)["ForkToy", "0"]

    assert (entries[-1]["signature"], entries[-1]["count"], entries[-1]["exit_cause"]) == (
        "0123456789ab",
        0,
        "oom_host",
    )
    assert entries[-1]["status"] == "unfixable"


def test_a_rerun_states_the_certificates_of_the_fixed_versions_or_the_reason_it_has_none(flow):
    batch, raised, killed = _run(flow)
    worklists = flow.tmp / "triage"
    triage(flow.store, worklists, batch)
    path = worklists / "ForkToy" / "0.yaml"
    entries = yaml.safe_load(path.read_text())
    entries[0].update({"class": "wrapper_bug", "rerun": "affected", "decided_by": "maintainer"})
    entries[0]["status"] = "fixed_in_version_1"
    path.write_text(yaml.safe_dump(entries, sort_keys=False))

    assert {item.certificate for item in rerun_batch(flow.store, worklists, batch).items} == {""}
    fixed = rerun_batch(flow.store, worklists, batch, certificates={"ForkToy": "0123456789abcdef"})
    assert {item.certificate for item in fixed.items} == {"0123456789abcdef"}
    assert sorted(item.key for item in fixed.items) == sorted(i.retry().key for i in batch.items if i.config == 5)

    reason = {"ForkToy": "a study (it has no certificate)"}
    without = rerun_batch(flow.store, worklists, batch, certificates={}, uncertified=reason)
    assert ({item.certificate for item in without.items}, without.uncertified) == ({""}, reason)


def test_a_rerun_someone_asked_for_is_no_failure_until_its_attempt_ended(flow):
    batch, raised, killed = _run(flow)

    assert flow.store.ask_rerun(killed, "a machine with more memory", by="maintainer")
    assert not flow.store.ask_rerun(killed, "once more", by="maintainer"), "an attempt is asked to run again once"

    assert killed.key not in {f.item.key for f in failures(flow.store, batch)}
    asked = flow.store.read_json(flow.store.key(killed, "rerun.json"))
    assert (asked["reason"], asked["by"]) == ("a machine with more memory", "maintainer")
    _commit(flow, killed.retry(), "hard_kill_timeout")
    assert killed.retry().key in {f.item.key for f in failures(flow.store, batch)}, "the next attempt failed for good"


def test_a_rerun_takes_a_failed_item_that_would_run_again_in_its_own_run(flow):
    """The workers of a run refuse the fixed code, so an item waiting for its next attempt there runs in the rerun."""
    batch, raised, killed = _run(flow)
    lost = next(item for item in batch.items if item.fold == 2)
    worklists = flow.tmp / "triage"
    triage(flow.store, worklists, batch)
    assert lost.key not in {f.item.key for f in failures(flow.store, batch)}
    signature = flow.store.record(lost).failure.signature
    decided = {"class": "infra", "rerun": "affected", "decided_by": "maintainer", "status": "fixed_in_version_1"}
    path = worklists / "ForkToy" / "0.yaml"
    path.write_text(yaml.safe_dump([*yaml.safe_load(path.read_text()), {"signature": signature, **decided}]))

    rerun = rerun_batch(flow.store, worklists, batch)

    assert lost.key in {f.item.key for f in failures(flow.store, batch, with_pending=True)}
    assert [item.key for item in rerun.items] == [lost.retry().key]


def test_an_entry_of_lost_machines_shows_where_in_the_fit_each_attempt_lost_its_machine(flow):
    item = flow.item()
    batch = flow.batch(item)
    attempt = item
    for fit_s in (351.0, 900.0, 362.0):
        flow.store.claim(attempt, "gone")
        flow.store.beat(attempt, "gone", {"open": [{"phase": "fit", "elapsed_s": fit_s}], "item": attempt.to_dict()})
        flow.storage.time += STALE_S + 1
        flow.store.fail_stale(attempt, "lost")
        attempt = attempt.retry()

    (entry,) = triage(flow.store, flow.tmp / "triage", batch)["ForkToy", "0"]

    assert entry["exit_cause"] == "infra"
    assert entry["lost_at"] == [f"{item.key.rsplit('/', 1)[0]}: a0 step 0 351 s, a1 step 0 900 s, a2 step 0 362 s"]
