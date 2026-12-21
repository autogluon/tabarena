"""Running one work item: seeds, budgets, clocks, the record and its arrays."""

from __future__ import annotations

from tabarena.run.arrays import CoreArrays, ag_pooled, labels_hash, read_arrays, rows_hash
from tabarena.run.budget import DEFAULT_MACHINE, LARGE_MACHINE, MACHINES, Budget, BudgetPolicy, deadline
from tabarena.run.environment import code_sha, code_shas, lock_hash
from tabarena.run.item import (
    SamplerDrawError,
    build_features,
    features_lacking,
    fetch_encoder_weights,
    item_status,
    mirror_lacks,
    open_split,
    prepare,
    record_failure,
    run_item,
    stage,
)
from tabarena.run.machine import Machine, RunEnv
from tabarena.run.plan import plan
from tabarena.run.record import (
    DataRefs,
    FailureRecord,
    ItemKey,
    MethodRef,
    PredictionRefs,
    Resources,
    RunRecord,
    Timing,
    Versions,
)
from tabarena.run.recorder import DeadlineExceededError, InvalidOutputError, Recorder, read_heartbeat, read_record
from tabarena.run.sampled_test import SampledTest, positions_in, sampled_rows
from tabarena.run.seeds import Seeds
from tabarena.run.work import WorkBatch, WorkItem

__all__ = [
    "DEFAULT_MACHINE",
    "LARGE_MACHINE",
    "MACHINES",
    "Budget",
    "BudgetPolicy",
    "CoreArrays",
    "DataRefs",
    "DeadlineExceededError",
    "FailureRecord",
    "InvalidOutputError",
    "ItemKey",
    "Machine",
    "MethodRef",
    "PredictionRefs",
    "Recorder",
    "Resources",
    "RunEnv",
    "RunRecord",
    "SampledTest",
    "SamplerDrawError",
    "Seeds",
    "Timing",
    "Versions",
    "WorkBatch",
    "WorkItem",
    "ag_pooled",
    "build_features",
    "code_sha",
    "code_shas",
    "deadline",
    "features_lacking",
    "fetch_encoder_weights",
    "item_status",
    "labels_hash",
    "lock_hash",
    "mirror_lacks",
    "open_split",
    "plan",
    "positions_in",
    "prepare",
    "read_arrays",
    "read_heartbeat",
    "read_record",
    "record_failure",
    "rows_hash",
    "run_item",
    "sampled_rows",
    "stage",
]
