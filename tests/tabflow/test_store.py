"""The run store: the batch, the claim, the commit with the record last, and the scan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tabarena.run import record_failure, run_item
from tabarena.run.recorder import STALE_S
from tabflow import RunStore
from tabflow.store import base_key
from tests.tabarena.run.helpers import toy_env


def _ran(flow, item):
    """Run an item in this process and return its local folder."""
    env = toy_env(flow.tmp / f"local-{item.config}-{item.fold}-{item.attempt}")
    run_item(item, env=env)
    return env.item_dir(item.method, item.key)


def test_a_run_has_one_batch(flow):
    batch = flow.batch(flow.item(), flow.item(1))
    flow.store.save_batch(batch)
    flow.store.save_batch(batch)

    assert flow.store.batch() == batch
    with pytest.raises(FileExistsError, match="another batch"):
        flow.store.save_batch(flow.batch(flow.item(2)))
    with pytest.raises(FileNotFoundError):
        RunStore(type(flow.storage)()).batch()


def test_one_worker_claims_an_attempt_and_the_heartbeat_is_its_lease(flow):
    item = flow.item()
    assert flow.store.status(item) == "missing"

    assert flow.store.claim(item, "worker-a")
    assert not flow.store.claim(item, "worker-b")
    assert flow.store.status(item) == "running"
    claimed = flow.store.read_json(flow.store.key(item, "heartbeat.json"))
    assert claimed["owner"] == "worker-a"
    assert claimed["host"]["name"] and set(claimed["host"]) == {"name", "boot_id"}  # which machine, which boot

    flow.storage.time += STALE_S + 1
    assert flow.store.status(item) == "stale"
    flow.store.beat(item, "worker-a", {"time": 5.0, "open": [{"phase": "fit"}]})
    beat = flow.store.read_json(flow.store.key(item, "heartbeat.json"))
    assert flow.store.status(item) == "running"
    assert (beat["time"], beat["child_time"], beat["open"]) == (flow.storage.time, 5.0, [{"phase": "fit"}])
    assert beat["host"] == claimed["host"]


def test_a_commit_uploads_the_record_last_and_the_log_of_a_failure(flow):
    done, failed = flow.item(), flow.item(5)
    log = flow.tmp / "log.txt"
    log.write_text("what the item printed")

    assert flow.store.commit(done, _ran(flow, done), log=log) == "ok"
    assert flow.store.commit(failed, _ran(flow, failed), log=log) == "failed"

    puts = [
        key for call, key in flow.storage.calls if call in ("put", "write") and key.startswith(flow.store.key(done))
    ]
    assert puts[-1] == flow.store.key(done, "record.json")
    assert flow.store.key(done, "test.parquet") in puts
    assert flow.store.key(done, "heartbeat.json") not in puts
    assert flow.store.key(done, "log.txt") not in flow.storage.files
    assert flow.storage.read(flow.store.key(failed, "log.txt")) == b"what the item printed"
    assert (flow.store.status(done), flow.store.status(failed)) == ("done", "failed")
    assert flow.store.record(failed).failure.exit_cause == "exception"


def test_a_scan_finds_the_latest_attempt_of_each_planned_item(flow):
    done, failed, running, stale, missing, retried = (
        flow.item(fold=0),
        flow.item(5),
        *(flow.item(k) for k in (1, 2, 3, 4)),
    )
    flow.store.commit(done, _ran(flow, done))
    flow.store.commit(failed, _ran(flow, failed))
    flow.store.claim(stale, "gone")
    flow.storage.time += STALE_S + 1
    flow.store.claim(running, "worker")
    record_failure(retried, "preempted", -15, "", store=flow.tmp / "pre")
    flow.store.commit(retried, flow.tmp / "pre" / retried.method / retried.key)
    again = retried.retry()
    flow.store.claim(again, "worker")
    flow.storage.calls.clear()

    states = {base_key(s.item): s for s in flow.store.scan([done, failed, running, stale, missing, retried])}

    assert {key: s.status for key, s in states.items()} == {
        base_key(done): "done",
        base_key(failed): "failed",
        base_key(running): "running",
        base_key(stale): "stale",
        base_key(missing): "missing",
        base_key(retried): "running",
    }
    assert states[base_key(retried)].item == again
    assert states[base_key(failed)].cause == "exception"
    assert states[base_key(failed)].signature == flow.store.record(failed).failure.signature
    assert [call for call, _ in flow.storage.calls].count("list") == 1
    reads = [key for call, key in flow.storage.calls if call == "read"]
    assert not any(key.startswith(flow.store.key(done)) for key in reads), "a done item is known from the listing"


def test_a_stale_attempt_gets_a_failure_record_from_its_last_heartbeat(flow):
    item = flow.item()
    flow.store.claim(item, "gone")
    flow.store.beat(
        item, "gone", {"time": 1.0, "open": [{"phase": "fit", "elapsed_s": 3.0}], "progress": {"children": 2}}
    )

    flow.store.fail_stale(item, "its machine is gone")
    first = flow.store.record(item)
    flow.store.fail_stale(item, "a second worker saw it too")

    assert first.status == "failed"
    assert (first.failure.exit_cause, first.failure.stage) == ("infra", "fit")
    assert first.failure.progress == {"children": 2}
    assert "its machine is gone" in first.failure.exception["message"]
    assert flow.store.record(item) == first
    assert json.loads(flow.storage.read(flow.store.key(item, "heartbeat.json")))["owner"] == "gone"


def test_an_attempt_that_failed_after_its_test_predictions_were_written_is_not_done(flow):
    lost, late, scored = flow.item(1), flow.item(fold=1), flow.item(fold=2)
    # the machine went away between the upload of the test predictions and of the record
    flow.store.claim(lost, "gone")
    flow.storage.write(flow.store.key(lost, "test.parquet"), b"predictions nobody scored")
    flow.store.fail_stale(lost, "its machine is gone", cause="preempted")
    # a second worker took the attempt for lost while its own worker committed it
    flow.store.commit(late, _ran(flow, late))
    flow.store.fail_stale(late, "seen as lost a moment too early")
    # an item that fails after its predict phase commits its files with a failure record
    folder = _ran(flow, scored)
    (folder / "record.json").unlink()
    results = folder.parents[len(Path(scored.method, scored.key).parts) - 1]
    record_failure(scored, "invalid", 0, "the score has no value", store=results)
    assert flow.store.commit(scored, folder) == "failed"
    assert flow.store.key(scored, "test.parquet") in flow.storage.files

    states = {base_key(s.item): s for s in flow.store.scan([lost, late, scored])}
    assert (states[base_key(lost)].status, states[base_key(lost)].cause) == ("failed", "preempted")
    assert states[base_key(late)].status == "done"  # the record that was written first governs
    assert (states[base_key(scored)].status, states[base_key(scored)].cause) == ("failed", "invalid")
