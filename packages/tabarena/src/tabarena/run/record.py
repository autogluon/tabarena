"""The record of one run: what a work item produced, typed and validated at write and at load."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

# pydantic resolves the field types below when the models are built, so these are imports of the run time
from data_foundry.task import Scores  # noqa: TC002
from pydantic import BaseModel, ConfigDict, Field

from tabarena.pipeline.element import ElementRef  # noqa: TC001
from tabarena.run.seeds import Seeds  # noqa: TC001

SCHEMA_VERSION = 2

ExitCause = Literal[
    "hard_kill_timeout",
    "predict_timeout",
    "graceful_time_limit",
    "oom_host",
    "oom_gpu",
    "exception",
    "signal",
    "preempted",
    "infra",
    "invalid",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FailureRecord(_Model):
    """Why an item failed. The item writes it for an exception, the launcher for an item it killed."""

    exit_cause: ExitCause
    stage: str
    """Where it happened: ``setup``, ``warmup``, ``sampler``, ``features``, ``fit``, ``predict``, ``save``."""
    exception: dict | None = None
    """Type, message, capped traceback, and whose code raised."""
    progress: dict = Field(default_factory=dict)
    """What was done, from the heartbeat."""
    budget_use: dict = Field(default_factory=dict)
    """The budget, and the seconds each stage had used."""
    data_shape: dict = Field(default_factory=dict)
    """Rows, features, classes, cells."""
    signature: str = ""
    """A hash of the exception type, the innermost frame, the stage and the cause: equal for one defect."""

    @staticmethod
    def sign(exit_cause: str, stage: str, exception: dict | None) -> str:
        """The signature of a failure."""
        parts = [exit_cause, stage, (exception or {}).get("type", ""), (exception or {}).get("frame", "")]
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:12]


class ItemKey(_Model):
    """Which item a record belongs to."""

    method: str
    method_version: str
    config: int
    dataset: str
    fit_key: str
    repeat: int
    fold: int
    seed_replicate: int = 0
    attempt: int = 0
    study: str = ""
    """The study the item ran under, by name; empty for an item of the leaderboard."""
    fallback: int = 0
    """The fallback step of the method the attempt ran; 0 for the method as it is."""


class MethodRef(_Model):
    """The method as it ran."""

    model_type: str
    ag_key: str | None = None
    hyperparameters: dict = Field(default_factory=dict)
    """The config, without the ``pipe.`` keys."""
    settings: dict = Field(default_factory=dict)
    """The resolved settings, without the pipeline."""
    n_children: int = 0
    repeats_done: int = 0
    refit: bool = False
    parallel_folds: bool = False
    refit_uses_folds: bool | None = None
    """Whether the refit took rounds or epochs from its fold models."""
    child_seeds: list[int] = Field(default_factory=list)
    child_val_errors: list[float] = Field(default_factory=list)
    size_rules_fired: list[str] = Field(default_factory=list)
    fit_metric_used: str | None = None
    """``task``, a metric name, or ``None``."""
    objective_used: str | None = None


class DataRefs(_Model):
    """Which rows the method received, validated and left out, and where they came from."""

    release: str | None = None
    manifest_sha256: str | None = None
    uuid: str
    problem_type: str
    n_fit_rows: int
    """The sampled rows: the row axis of every array of the train side."""
    n_test_rows: int
    """The predicted rows: the whole test side, or the rows of ``test_sample``."""
    test_sample: dict | None = None
    """The sample of the test side a study's item predicted (:class:`tabarena.run.SampledTest`), drawn with the
    data seed; ``None`` when every test row was predicted."""
    n_features_in: int
    n_features_model: int
    fit_rows_hash: str
    val_rows_hash: str | None = None
    fold_of_hash: str | None = None
    val_kind: str | None = None
    oof_coverage: float | None = None
    """The share of the sampled rows with a validation prediction."""
    child_fit_rows: list[int] = Field(default_factory=list)
    classes_fitted: int | None = None
    rows_dropped: int = 0
    dropped_rows_hash: str | None = None
    train_labels_hash: str
    test_labels_hash: str | None = None


class Timing(_Model):
    """The clocks of a run, in seconds."""

    fit_s: float
    predict_s: float
    """The two clocks as measured, without the seconds that went into reading feature-cache hits."""
    fit_no_val_s: float | None = None
    """The part of ``fit_s`` the test prediction depends on; ``None`` for a system."""
    cached_fit_s: float = 0.0
    cached_predict_s: float = 0.0
    """Stored seconds of feature-cache hits; evaluation adds them to the measured seconds."""
    child_fit_s: list[float] = Field(default_factory=list)
    child_val_predict_s: list[float] = Field(default_factory=list)
    child_test_predict_s: list[float] | None = None
    refit_s: float | None = None
    fits_at_predict: bool = False
    parts: dict[str, float] = Field(default_factory=dict)
    """``sampler``, ``features``, ``model``, ``validation``, ``post``, ``read``, ``warmup``, ``prepare_predict``, ..."""
    feature_cache: dict[str, str] = Field(default_factory=dict)
    """Per feature step: ``hit``, ``miss`` or ``off``."""
    cached_step_s: dict[str, dict[str, float]] = Field(default_factory=dict)
    """Per feature step read from the cache: its stored seconds on the train rows (``fit``) and on the test rows
    (``predict``). The two sums are ``cached_fit_s`` and ``cached_predict_s``. Empty in a record written before
    the field existed."""


class Resources(_Model):
    """What the item had, and what it used."""

    cpus: int
    gpus: int
    memory_gb: float
    disk_gb: float
    peak_memory_gb: float
    peak_gpu_memory_gb: float | None = None
    memory_estimate_gb: float | None = None
    """The most memory a model of the fit estimated its own fit to need; ``None`` when the method reports none."""
    gpu_memory_estimate_gb: float | None = None
    machine: str = ""
    """A reference to the profile that is written once per VM or job."""


class PredictionRefs(_Model):
    """The arrays of a run and how the final prediction follows from them."""

    files: dict[str, str] = Field(default_factory=dict)
    """A file name to its sha256."""
    post_params: dict = Field(default_factory=dict)
    post_report: dict = Field(default_factory=dict)
    derived: dict[str, str] = Field(default_factory=dict)
    """An array that is left out, and the named reduction that gives it."""


class Versions(_Model):
    """The code a run executed."""

    tabarena: str = ""
    autogluon: str = ""
    data_foundry: str = ""
    method_package: str = ""
    lock_hash: str = ""
    fetched_files: dict[str, str] = Field(default_factory=dict)
    api_versions: list[str] = Field(default_factory=list)
    certificate: str = ""


class RunRecord(_Model):
    """One run of one config or system on one outer split."""

    schema_version: Literal[2] = SCHEMA_VERSION
    status: Literal["running", "ok", "failed"]
    failure: FailureRecord | None = None
    item: ItemKey
    method: MethodRef
    pipeline: dict[str, ElementRef]
    """All seven elements: id, version, parameters."""
    seeds: Seeds
    data: DataRefs | None = None
    scores: Scores | None = None
    timing: Timing | None = None
    resources: Resources | None = None
    predictions: PredictionRefs = Field(default_factory=PredictionRefs)
    versions: Versions = Field(default_factory=Versions)
    method_reported: dict[str, Any] = Field(default_factory=dict)
    """What the method reports about itself: API version, server timings, retries."""
