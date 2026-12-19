"""What a model tries when it does not fit: its fallback steps, and the reductions the steps are made of.

Every item first runs the method as its config states it, on all rows and columns. When that attempt runs out of
memory or time (``RESOURCE_CAUSES``), the next attempt takes the model's first fallback step, and so on down the
model's ladder, the way a practitioner who meets a table their model cannot fit tries less and less compute until
it fits: fit the folds one after the other, then cap the hyperparameters that make a config expensive, then drop
columns, then subsample rows. A model that fits every table never takes a step. The steps belong to the model and
not to the dataset: the model class states them once (``fallbacks``, :attr:`MethodSettings.fallbacks`), the least
reduction first, they are the same for every dataset, and each step engages only above a shape (a column cap
leaves a narrower table as it is), so a table that fits keeps all of its data. The record of an attempt states the
step it ran (``item.fallback``), and a new step is a new version of the method.

:func:`ladder` writes the steps as what each one adds to the step before. The reductions, in the order a ladder
takes them: :data:`SEQUENTIAL_FOLDS` fits the folds of a bag one after the other, so one copy of the data is in
memory instead of one per fold (the last resort for a memory estimate that is still too low, see the
benchmark-model skill); :class:`CapsMixin` gives a model the ``caps`` and ``floors`` hyperparameters, bounds that
lower or raise only the configs past them; :data:`MAX_COLS` is AutoGluon's ``ag.keep_top_features``, which fits a
wider table on its columns of the highest univariate F-score; and :func:`row_cap` is a step's ``pipe.sampler`` key,
a sample of the train rows within Data Foundry's draw that keeps whole groups and the newest rows of a temporal
task, drawn once before the inner folds. :class:`GpuFoldsMixin` is no step: it gives a GPU model whose host estimate
counts its tensors on the card a GPU estimate, so its folds share the card without running out of it.
"""

from __future__ import annotations

from typing import Any, ClassVar

MAX_COLS = "ag.keep_top_features"
"""The hyperparameter that caps the columns: AutoGluon keeps that many of the highest univariate F-score on the train
rows of a fit, for every later frame too, and counts only them in its memory estimates."""
SUBSAMPLE_CELLS = "ag.subsample_cells"
"""The hyperparameter that fits a model on a sample of its train rows within that many cells (rows x kept columns),
drawn by AutoGluon in each fit: whole groups when the bag gets them, else each class's share. For a model that samples
its own context per fit; other models take :func:`row_cap`, one sample before the inner folds."""
CAPS = "caps"
"""The hyperparameter of upper bounds on other hyperparameters (``{"max_depth": 7}``); :class:`CapsMixin` applies it."""
FLOORS = "floors"
"""The hyperparameter of lower bounds on other hyperparameters (``{"min_samples_leaf": 5}``)."""
SEQUENTIAL_FOLDS = {"set.parallel_folds": False}
"""The config key that fits the folds of a bag one after the other, so one copy of the data is in memory at a time."""
_UNSET = object()


def row_cap(max_rows: int, max_cells: int, *, min_rows: int = 1) -> dict[str, Any]:
    """The config key that fits the model on at most ``max_rows`` rows and ``max_cells`` cells of the train side.

    The cells count the feature columns of the task as it ships them, and leave at least ``min_rows`` rows however
    wide the task is (a model with a column cap fits fewer columns than the cells count). The value is the reference
    of the pipeline's ``stratified_subsample`` sampler, written out so that a model module does not import the
    pipeline.
    The sample is drawn within the rows Data Foundry drew for the row budget, with the task's groups and time
    kept: the feature steps are fitted on Data Foundry's rows and read the cache every method shares, and only
    the model gets fewer.
    """
    params = {"max_rows": max_rows, "max_cells": max_cells, "min_rows": min_rows, "above_classes": None}
    return {"pipe.sampler": {"id": "stratified_subsample", "version": 2, "params": params}}


def ladder(*steps: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """Fallback steps written as what each one adds to the step before.

    Step ``k`` is steps ``1`` to ``k`` merged: a key a later step names replaces its value from an earlier step,
    and ``caps`` and ``floors`` merge by hyperparameter, so a step that caps another hyperparameter keeps the
    caps before it. A model whose later step drops a reduction of an earlier one states its steps whole instead.

    Example:
        ``ladder(SEQUENTIAL_FOLDS, {CAPS: {"max_depth": 7}}, row_cap(250_000, 500_000_000))`` fits the folds
        in sequence, then also caps the depth at 7, then also fits on a sample of at most 250,000 rows.
    """
    out: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for step in steps:
        merged = {**current, **step}
        for key in (CAPS, FLOORS):
            if key in current and key in step:
                merged[key] = {**current[key], **step[key]}
        out.append(merged)
        current = merged
    return tuple(out)


class GpuFoldsMixin:
    """A GPU model whose host memory estimate (``_estimate_memory_usage_static``) counts the tensors on its card.

    The estimate then doubles as the GPU estimate, which AutoGluon's fold scheduler reads to put no more folds
    of a bag on one card than fit in its memory (``_max_folds_in_parallel_with_vram``); without one, every fold
    lands on the same card. The estimate only spreads the folds: the GPU memory check that would skip a fit the
    estimate finds too large is off (``max_gpu_memory_usage_ratio=None``), so a fit always runs and a real
    out-of-memory error goes to the fallback steps.
    """

    _default_auxiliary_params_extra: ClassVar[dict] = {"max_gpu_memory_usage_ratio": None}

    @classmethod
    def _estimate_gpu_memory_usage_static(cls, **kwargs) -> int:
        return cls._estimate_memory_usage_static(**kwargs)


class CapsMixin:
    """Bounds on the hyperparameters of a config: ``caps`` from above, ``floors`` from below.

    A bound never makes a config more expensive: a config below a cap keeps its value. A hyperparameter that the
    config leaves unset takes the library's default, which the class states in :attr:`cap_defaults` (``None``
    for no limit, which a cap then sets and a floor keeps); one without a stated default is left unset. A value
    that is not a number (``"sqrt"`` for a forest's ``max_features``) is left as it is, unless the class reads it
    as one (:meth:`_cap_value`). The library never gets ``caps`` or ``floors``.
    """

    #: The library's default of each hyperparameter a bound may name, when the config leaves it unset.
    cap_defaults: ClassVar[dict[str, Any]] = {}

    def _cap_default(self, name: str) -> Any:
        return self.cap_defaults.get(name, _UNSET)

    def _cap_value(self, name: str, value: Any) -> Any:
        """The value of hyperparameter ``name`` as a number a bound compares, where the library takes another form."""
        return value

    def _get_model_params(self, convert_search_spaces_to_default: bool = False) -> dict:
        params = super()._get_model_params(convert_search_spaces_to_default=convert_search_spaces_to_default)
        bounds = [(params.pop(CAPS, None) or {}, min), (params.pop(FLOORS, None) or {}, max)]
        for given, pick in bounds:
            for name, bound in given.items():
                value = params.get(name, self._cap_default(name))
                if value is _UNSET:
                    continue
                value = self._cap_value(name, value)
                if value is None:
                    if pick is min:
                        params[name] = bound
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    params[name] = pick(value, bound)
        return params
