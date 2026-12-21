"""The failures of a run as a worklist: one entry per signature, for an agent to propose and a maintainer to decide.

```yaml
# <folder>/<method>/<method version>.yaml
- signature: 7c1e9a
  count: 14                       # items with this signature
  exit_cause: oom_host            # read from the records, refreshed by every `tabflow triage`
  stage: predict
  exception: "builtins.MemoryError: ..."
  items: [dataset/r0_f0/c0/a0, ...]
  lost_at: ["dataset/r0_f0/c0: a0 step 0 352 s, a1 step 0 350 s"]  # fit time of each lost attempt
  class: too_much_memory          # from here on: written by people, kept by every `tabflow triage`
  evidence: "peak 61 GB of 64 GB at predict on tasks above 800k rows"
  fix: "predict in chunks sized from ctx.memory_gb"
  rerun: affected                 # all | affected | none
  rerun_reason: "the change is guarded by rows > 800k"
  decided_by: maintainer
  status: fixed_in_version_3      # fixed_in_version_N | unfixable | open
```
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from tabarena.run import WorkBatch, WorkItem, code_sha, lock_hash
from tabflow.store import base_key
from tabflow.worker import MAX_ATTEMPTS, next_try, runs_again

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from tabarena.run import RunRecord
    from tabflow.store import RunStore

CLASSES = (
    "too_slow",
    "too_much_memory",
    "wrapper_bug",
    "upstream_bug",
    "harness_bug",
    "infra",
    "data_issue",
    "intrinsic_over_budget",
    "intrinsic_over_hardware",
    "unsupported_input",
    "upstream_wontfix",
)
DECIDED = {"class": "", "evidence": "", "fix": "", "rerun": "", "rerun_reason": "", "decided_by": "", "status": "open"}
"""The fields people fill in, with their values in a new entry."""
EXAMPLES = 5


@dataclass(frozen=True)
class Failure:
    """One planned item whose latest attempt failed and does not run again by itself."""

    item: WorkItem
    record: RunRecord

    @property
    def signature(self) -> str:
        """The signature of the failure record."""
        return self.record.failure.signature

    @property
    def version(self) -> str:
        """The method version of the record; ``0`` when the item ended before it knew its method."""
        return self.record.item.method_version or "0"


def failures(
    store: RunStore,
    batch: WorkBatch | None = None,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    with_pending: bool = False,
) -> list[Failure]:
    """The planned items of a run that failed for good, with their records.

    Args:
        store: The run store.
        batch: The run's batch; read from the store when ``None``.
        max_attempts: The attempts an item with a retried cause has.
        with_pending: Also the failed items that run again in their own run (a retried cause, a fallback step
            or a rerun someone asked for). A rerun store needs them: the workers of the run refuse code other
            than the one it was planned with, so after a fix those items run only in the rerun.
    """
    found = []
    for state in store.scan((batch or store.batch()).items):
        if state.status != "failed" or (not with_pending and runs_again(state, max_attempts)):
            continue
        record = store.record(state.item)
        if record is not None and record.failure is not None:
            found.append(Failure(state.item, record))
    return found


def fit_seconds(phases: Iterable[dict[str, Any]] | None) -> float | None:
    """How many seconds into its fit a heartbeat's open phases are; ``None`` outside the fit."""
    for phase in phases or []:
        if phase.get("phase") == "fit":
            return float(phase.get("elapsed_s") or 0.0)
    return None


def lost_at(store: RunStore, found: Iterable[Failure]) -> list[str]:
    """Where in its fit each lost attempt of an entry's example items lost its machine, by item; empty for failures
    the items recorded themselves.

    Losses of one item at the same point of the fit on several machines suggest a host that ran out of memory:
    it froze and its scheduler took it for a lost machine. Whether the item then takes its next fallback step is
    decided in triage, from these times, the memory the item and its other splits used, and the machine's
    memory; the run itself keeps recording such losses as lost machines.
    """
    lost = []
    for failure in sorted(found, key=lambda f: f.item.key)[:EXAMPLES]:
        times = []
        for attempt in range(failure.item.attempt + 1):
            record = failure.record if attempt == failure.item.attempt else None
            record = record or store.record(dataclasses.replace(failure.item, attempt=attempt))
            if record is None or record.failure is None:
                continue
            if (record.failure.exception or {}).get("raised_by") != "launcher":
                continue
            fit = fit_seconds((record.failure.budget_use or {}).get("open"))
            if fit is not None:
                times.append(f"a{attempt} step {record.item.fallback} {fit:.0f} s")
        if times:
            lost.append(f"{failure.item.key.rsplit('/', 1)[0]}: {', '.join(times)}")
    return lost


def _path(folder: Path, method: str, version: str) -> Path:
    return Path(folder) / method / f"{version}.yaml"


def read_worklist(folder: Path, method: str, version: str) -> list[dict[str, Any]]:
    """The entries of one worklist file; empty when it does not exist."""
    path = _path(folder, method, version)
    return list(yaml.safe_load(path.read_text()) or []) if path.is_file() else []


def triage(store: RunStore, folder: str | Path, batch: WorkBatch | None = None) -> dict[tuple[str, str], list[dict]]:
    """Group the failures of a run by signature and write one worklist per method and version.

    What people wrote into an entry is kept. Counts, causes and example items are replaced by the run's
    current ones, and an entry whose failures are gone stays with a count of 0.

    Args:
        store: The run store.
        folder: Where the worklists are kept: ``<folder>/<method>/<version>.yaml``.
        batch: The run's batch; read from the store when ``None``.

    Returns:
        The entries of each worklist, by method and version.
    """
    folder = Path(folder)
    groups: dict[tuple[str, str], dict[str, list[Failure]]] = defaultdict(lambda: defaultdict(list))
    for failure in failures(store, batch):
        groups[failure.item.method, failure.version][failure.signature].append(failure)
    worklists = {}
    for (method, version), by_signature in sorted(groups.items()):
        known = {entry["signature"]: entry for entry in read_worklist(folder, method, version)}
        entries = []
        for signature in sorted(set(known) | set(by_signature), key=lambda s: -len(by_signature.get(s, ()))):
            found = by_signature.get(signature, [])
            old = known.get(signature, {})
            entry = {"signature": signature, "count": len(found)}
            if found:
                failure = found[0].record.failure
                exception = failure.exception or {}
                message = str(exception.get("message", "")).strip().splitlines()
                entry.update(
                    exit_cause=failure.exit_cause,
                    stage=failure.stage,
                    exception=f"{exception.get('type', '')}: {message[-1][:300] if message else ''}",
                    raised_by=exception.get("raised_by", ""),
                    items=sorted(f.item.key for f in found)[:EXAMPLES],
                    datasets=len({f.item.task.name for f in found}),
                )
                if lost := lost_at(store, found):
                    entry["lost_at"] = lost
            else:
                entry.update({k: old[k] for k in ("exit_cause", "stage", "exception", "raised_by") if k in old})
            entry.update({name: old.get(name, default) for name, default in DECIDED.items()})
            entries.append(entry)
        path = _path(folder, method, version)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(entries, sort_keys=False, width=120, allow_unicode=True))
        worklists[method, version] = entries
    return worklists


def _decision(folder: Path, failure: Failure) -> dict[str, Any]:
    entries = read_worklist(folder, failure.item.method, failure.version)
    return next((entry for entry in entries if entry.get("signature") == failure.signature), {})


def is_decided(entry: dict[str, Any]) -> bool:
    """Whether a maintainer closed an entry: a class, a status other than ``open``, and a name."""
    status = str(entry.get("status") or "open")
    closed = status == "unfixable" or status.startswith("fixed_in_version_")
    return closed and entry.get("class") in CLASSES and bool(entry.get("decided_by"))


def untriaged(store: RunStore, folder: str | Path, batch: WorkBatch | None = None) -> list[Failure]:
    """The failures of a run without a closed entry in the worklists. A run with any is not complete."""
    return [f for f in failures(store, batch) if not is_decided(_decision(Path(folder), f))]


def rerun_batch(
    store: RunStore,
    folder: str | Path,
    batch: WorkBatch | None = None,
    *,
    certificates: Mapping[str, str] | None = None,
    uncertified: Mapping[str, str] | None = None,
    earlier: Iterable[RunStore] = (),
    replanned: WorkBatch | None = None,
) -> WorkBatch:
    """The items to run again after fixes, as the worklists decide: a new batch for this environment.

    An entry with ``rerun: all`` reruns every item of its method, ``affected`` the items with its signature,
    and ``none`` nothing. Only entries with a ``fixed_in_version_N`` status count. Every item is planned as the
    attempt after its latest one in ``store`` and in the ``earlier`` reruns of that run, so the item folders of
    the run and of its reruns pack into one upload (``tabarena.store pack --items <run> --items <rerun>``), in
    which the last attempt governs. An item of an ``affected`` entry that an earlier rerun finished is not
    planned again: its failure is fixed and its record is there. A failed item that would run again in ``store``
    (a fallback step, a retried cause) counts too, as the attempt that follows: plan a rerun once the workers
    of the run are gone, since they refuse the fixed code.

    Args:
        store: The run whose failures were triaged.
        folder: The folder of the worklists.
        batch: The batch of the run; read from the store when ``None``.
        earlier: The run stores of the reruns that were planned from ``store`` before. An attempt one of them
            planned is taken, whether it ran or not: two stores with the same attempt of an item do not pack.
            An item whose latest attempt there is done reruns only under an entry with ``rerun: all``.
        certificates: Per method, the key of the certificate of its fixed version. Given, every item states the
            key of its method, or none. ``None`` keeps the keys the items were planned with.
        uncertified: Per method that reruns without a certificate that holds, the reason; kept in the batch.
        replanned: The same items as a plan of today states them. An item to rerun takes its budget, its study,
            its machine tier and whether it may be preempted from there, so a fix in the plan itself (a limit
            or an element of a study) reaches the rerun. ``None`` reruns every item as it was planned.

    Raises:
        ValueError: ``replanned`` is a plan of another release, of another environment or of other code than
            this one, lacks an item to rerun, or states one under another study or another sample of the test
            side than the run.
    """
    batch = batch or store.batch()
    if replanned is not None and replanned.release != batch.release:
        raise ValueError(f"The plan to rerun from is of {replanned.release}, and the run is of {batch.release}.")
    if replanned is not None and (replanned.lock_hash, replanned.code_sha) != (lock_hash(), code_sha()):
        raise ValueError(
            "The plan to rerun from was made in another environment or from other code than this one, which the "
            "rerun is planned for: plan the items again here."
        )
    today = None if replanned is None else {(item.method, base_key(item)): item for item in replanned.items}
    methods, keys = set(), set()
    for failure in failures(store, batch, with_pending=True):
        entry = _decision(Path(folder), failure)
        if not (is_decided(entry) and str(entry["status"]).startswith("fixed_in_version_")):
            continue
        if entry.get("rerun") == "all":
            methods.add(failure.item.method)
        elif entry.get("rerun") == "affected":
            keys.add((failure.item.method, base_key(failure.item)))
    taken: dict[tuple[str, str], int] = {}
    finished: set[tuple[str, str]] = set()
    for other in earlier:
        for state in other.scan(other.batch().items):
            at = (state.item.method, base_key(state.item))
            if state.item.attempt >= taken.get(at, -1):  # the latest attempt of the item says whether it is done
                if state.status == "done":
                    finished.add(at)
                else:
                    finished.discard(at)
            taken[at] = max(taken.get(at, -1), state.item.attempt)
    items = []
    for state in store.scan(batch.items):
        at = (state.item.method, base_key(state.item))
        if at[0] not in methods and (at not in keys or at in finished):
            continue
        item = next_try(state) if state.status != "missing" else state.item
        if today is not None:
            if at not in today:
                raise ValueError(f"The plan to rerun from lacks {at[0]} on {at[1]}: plan the items of the run again.")
            now = today[at]
            if now.study_name != item.study_name:
                raise ValueError(
                    f"The plan to rerun from states {at[0]} on {at[1]} under the study "
                    f"{now.study_name or '(none)'}, and the run under {item.study_name or '(none)'}: plan the "
                    "items again under the study of the run."
                )
            if now.test_sample != item.test_sample:
                raise ValueError(
                    f"The plan to rerun from states the sample {now.test_sample} of the test side for {at[0]} on "
                    f"{at[1]}, and the run {item.test_sample}: a rerun predicts the rows the other items of its "
                    "run predicted. Another sample is another study."
                )
            item = dataclasses.replace(
                item, budget=now.budget, study=now.study, machine=now.machine, preemptible=now.preemptible
            )
        items.append(dataclasses.replace(item, attempt=max(item.attempt, taken.get(at, -1) + 1)))
    if certificates is not None:
        items = [dataclasses.replace(item, certificate=certificates.get(item.method, "")) for item in items]
    return WorkBatch(
        items=tuple(items),
        release=batch.release,
        lock_hash=lock_hash(),
        code_sha=code_sha(),
        uncertified=dict(uncertified or {}),
    )
