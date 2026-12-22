"""Benchmark a self-contained ML system (one that isn't a single AutoGluon model) on TabArena.

Subclass :class:`ExternalSystemModel` to wrap any system that does its own preprocessing, training,
and prediction — for example an AutoML tool or an LLM-driven agent. See
``examples/benchmarking/run_quickstart_tabarena_system.py`` for a runnable example.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from tabarena.legacy.benchmark.exec_models.base import AbstractExecModel

if TYPE_CHECKING:
    import pandas as pd
    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata


class ExternalSystemModel(AbstractExecModel):
    """Wrap your own ML system so TabArena can benchmark it.

    Subclass this and implement:

    * ``_fit_system(self, X, y, *, target_name, problem_type, eval_metric, validation_metadata,
      num_cpus, num_gpus, memory_limit, time_limit)`` — train your system and return ``self``.
      Everything the fit needs is passed in (so you never read it off ``self``): the raw training
      frames, the label column name (``target_name`` — its real, semantic name when known), the
      task's problem type / metric / ``validation_metadata`` (group / time columns), and the compute
      budget. ``X`` is yours to edit in place — no defensive copy needed. There is no validation
      split (carve your own from ``X``/``y`` if you want one).
    * ``_predict(self, X)`` — predictions for a regression task (a ``Series`` indexed like ``X``).
    * ``_predict_proba(self, X)`` — class probabilities for a classification task (a ``DataFrame``
      with one column per class label, indexed like ``X``). Implement whichever your task needs.

    ``eval_metric`` names the task metric. A name does not carry a task's weights, scoring units or
    metric parameters, so a run of the TabArena-v0.2 path also sets ``self.task_scorer`` for the
    length of the fit: the task's own metric, bound to the rows the system is handed.
    ``self.task_scorer.on(rows)(Predictions(values, kind=..., index=rows))`` is the error (lower is
    better) of predictions for any subset of those rows, named by their index values in ``X``, with
    ``Predictions`` from ``data_foundry.task``. Using it is the system's choice. A system that
    optimises it sets ``self.fit_metric_used = "task"``, and the record of the run then says so.
    ``task_scorer`` is ``None`` on the legacy arenas.

    The system validates as it chooses. For that, a run of the TabArena-v0.2 path also sets
    ``self.task_info`` (the task's ``TaskInfo`` from ``data_foundry.task``, with every column role in
    ``task_info.column_roles``) and ``self.fit_roles`` (the role columns of the fit rows as stored, by
    name and indexed like ``X``: groups, a time, also one that dates the label and is therefore in no
    test row, units, entities, weights) for the length of the fit. A system that would rather validate on
    the run's own inner folds sets ``uses_run_folds = True``: it then gets ``self.fold_of``, a fold
    number per row of ``X``, on a task with groups, a time or entities (``None`` elsewhere). All three are
    ``None`` on the legacy arenas.

    Your system is handed the raw data and does its own preprocessing and label handling; TabArena
    fixes the data splits and scoring, so results stay comparable to the leaderboard. Add ``__init__``
    arguments for your system's settings (forward ``**kwargs`` to ``super().__init__``) and a
    ``cleanup`` method to free files / memory. Two optional untimed hooks are available. For the
    warm-up before the timed fit, declare ``warmup_modules = ("yourlib",)`` and/or
    ``warmup_torch_device = True`` on the subclass for an import-plus-CUDA warm-up (the CUDA
    decision follows ``num_gpus`` from ``fit_kwargs``), or override the ``warmup_fn`` property for
    anything else (runtime startup, kernel compilation); it must stay data-independent, should
    start from ``self._declared_warmup()`` and return the ``WarmupReport``. The synthetic dummy fit
    is off for systems (``warmup_dummy_fit = False``): fitting a whole pipeline is too heavy for a
    warm-up. For inference-side preparation around the timed predict, override ``pre_predict`` (bring
    your fitted system into serving state; it may touch the fitted system but never the test data)
    and release the served state in ``cleanup``, after the post-evaluate consumers (metadata) ran. A
    system that predicts through an AutoGluon predictor should use
    ``tabarena.legacy.benchmark.exec_models.persist_inference.persist_for_inference`` in ``pre_predict`` and
    ``release_after_inference`` in ``cleanup`` (see ``systems/autogluon/system.py``), so its
    ``persisted_models`` are recorded like a wrapper's. A system predicts from its served, in-memory
    state; disk loads inside the timer are the system's own choice. ``uses_ray`` is False by
    default: set ``uses_ray = True`` when any code path of your system can start Ray (an AutoGluon
    predictor that bags does). See
    ``AbstractExecModel`` for the contracts and
    ``examples/benchmarking/run_quickstart_tabarena_system.py`` for a runnable example.
    """

    # An external system gets the raw data and does its own preprocessing, label handling, and
    # validation, so there is no out-of-fold / validation artifact to report.
    preprocess_data = False
    preprocess_label = False
    can_get_oof = False
    can_get_error_val = False
    uses_run_folds = False

    # Declarative warm-up defaults (see the class docstring and ``AbstractExecModel.warmup_fn``).
    warmup_modules: ClassVar[tuple[str, ...]] = ()
    warmup_torch_device: ClassVar[bool] = False
    warmup_dummy_fit: ClassVar[bool] = False

    #: The task metric bound to the handed rows, while a fit of the TabArena-v0.2 path runs (class docstring).
    task_scorer: Any = None
    #: What the system optimised when that is not ``eval_metric``: ``"task"`` after using ``task_scorer``.
    fit_metric_used: str | None = None

    def __init__(self, *, fit_kwargs: dict | None = None, **kwargs):
        super().__init__(**kwargs)
        # Compute budget, passed (and auto-detected) the same way as for every other method, and
        # forwarded to ``_fit_system`` so subclasses see it as an explicit fit input.
        fit_kwargs = fit_kwargs or {}
        self.num_cpus = fit_kwargs.get("num_cpus")
        self.num_gpus = fit_kwargs.get("num_gpus")
        self.memory_limit = fit_kwargs.get("memory_limit")
        self.time_limit = fit_kwargs.get("time_limit")

    @property
    def num_cpus_budget(self) -> int | None:
        """The system's ``num_cpus`` (``None`` when unconstrained)."""
        return self.num_cpus

    def _fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        """Pass the full fit context to ``_fit_system`` (dropping the unused ``X_val`` / ``y_val``).

        ``X`` is handed over as a frame the system may edit in place: the frame itself when the call
        owns it (``data_owned``, as ``fit_custom`` passes), otherwise a defensive copy so the caller's
        training frame is never modified.
        """
        X = X if kwargs.get("data_owned", False) else X.copy()
        random_state = self._split_seed if isinstance(self._split_seed, int) else None
        return self._fit_system(
            X,
            y,
            target_name=self.validation_metadata.get_target_name(),
            problem_type=self.problem_type,
            eval_metric=self.eval_metric,
            validation_metadata=self.validation_metadata,
            num_cpus=self.num_cpus,
            num_gpus=self.num_gpus,
            memory_limit=self.memory_limit,
            time_limit=self.time_limit,
            random_state=random_state,
        )

    def _fit_system(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        target_name: str,
        problem_type: str,
        eval_metric: Scorer,
        validation_metadata: ValidationMetadata,
        num_cpus: int | None,
        num_gpus: int | None,
        memory_limit: float | None,
        time_limit: float | None,
        random_state: int | None,
    ):
        """Train the system on the full training data and return ``self`` — implement this.

        The one method a subclass must implement.

        There is no validation split — an external system trains on all the data and carves its own
        internal validation from ``X`` / ``y`` if it wants one. The data is handed over raw (your
        system does its own preprocessing and label handling), while TabArena fixes the shared
        evaluation protocol (data splits, feature names, test-row shuffle, scoring), so results stay
        comparable to the leaderboard.

        Args:
            X: Training features, raw and unprocessed. You may edit it in place (e.g. append the
                target column) without a defensive copy: the base hands over the owned frame when the
                task lazy-loads its data, otherwise a copy, so the caller's frame is never modified.
            y: Training labels, raw and aligned with ``X`` by index.
            target_name: The name to give the label column — the task's real target name when known,
                else a safe sentinel (``validation_metadata.get_target_name()``). Passed explicitly so
                that, when the label is materialized as a column (e.g. ``X[target_name] = y``), it
                keeps its *semantic* name; this matters for systems that read column names (LLM-driven
                agents, name-aware preprocessing, ...) rather than a meaningless placeholder.
            problem_type: One of ``"binary"``, ``"multiclass"``, or ``"regression"``.
            eval_metric: The AutoGluon ``Scorer`` the task is scored with (also useful to optimize for).
            validation_metadata: The task's split metadata; read the fields your system needs —
                ``target_name``, ``group_on``, ``time_on``, ``group_time_on``, ``stratify_on``,
                ``group_labels``, ``split_time_horizon`` / ``split_time_horizon_unit``.
            num_cpus: CPU budget for the fit (``None`` = unconstrained / the system's own default).
            num_gpus: GPU budget for the fit (``None`` = unconstrained / the system's own default).
            memory_limit: Memory budget in GB for the fit (``None`` = unconstrained).
            time_limit: Wall-clock budget in seconds for the fit (``None`` = no limit).
            random_state: Per-test-split random seed, derived from the split index so each split gets
                distinct but reproducible randomness. ``None`` when no split seed is available (e.g.
                 a direct ``fit`` outside the runner); seed your system from it and apply your own default
                when ``None``.

        Returns:
            ``self``, fitted and ready for ``_predict`` / ``_predict_proba``.
        """
        raise NotImplementedError
