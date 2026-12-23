from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    from tabarena.models._method_metadata import MethodMetadata
    from tabarena.utils.training_data import TrainingData


@dataclass(frozen=True)
class ModelInfo:
    """Unified per-model contribution: model class, search space, metadata.

    Each `tabarena.models.<key>` package exports a `<key>_info: ModelInfo`
    that bundles the AutoGluon wrapper, the HPO search-space generator, and
    the `MethodMetadata` artifact entry. The auto-discovery registry (see
    :func:`tabarena.models.discover_models`) collects these into a single
    `MODEL_REGISTRY` keyed by `ag_name`.

    Attributes:
    ----------
    model_cls
        The AutoGluon model class (subclass of `AbstractModel`).
    search_space
        Callable that returns a `ConfigGenerator` (or compatible object) for
        this model's HPO search space.
    method_metadata
        The `MethodMetadata` artifact entry describing the benchmarked
        results (compute, ag_key, default config, etc.).
    pip_extra
        Pip-install specs required to use this model (e.g. `("tabstar==1.2.0",)`).
        Empty tuple means no extra dependencies beyond the base install.
    prefetch_weights
        Optional zero-arg ``prefetch_weights`` callable that ensures this model's (foundation)
        weights are present locally — by convention a ``prefetch_weights`` function in the model's
        ``model.py`` (or its ``info.py`` for models supported out of the box via an external class).
        It may return nothing, or the local path(s) it fetched (a path, an iterable of paths, or a
        mapping whose values are paths, for example ``{task: local_path}``); returned paths are
        checked for existence and an empty collection counts as a partial prefetch.
        ``None`` (the default) means the model has nothing to prefetch (tree / linear baselines).
        Consumed by :func:`tabarena.models.prefetch.prefetch_weights`, the single standardized entry
        point for warming weights before a benchmark runs.
    training_data
        What the pretrained weights were trained on (:class:`tabarena.utils.training_data.TrainingData`):
        whether any real data, and where the authors say so. Weights (``prefetch_weights`` is set) without a
        statement count as trained on real data. ``None`` for a model without pretrained weights.
    superseded
        True when a newer entry has replaced this one and the two cannot be installed together,
        because `pip_extra` pins a version the newer entry excludes. The model stays registered so
        its published results remain loadable, but it is left out of the installable extras (see
        :mod:`tabarena.tools.sync_pyproject_extras`) and skipped by the model smoke tests, since the
        environment necessarily carries the newer entry's dependency. `TabDPT_GPU` (needs
        `tabdpt<1.2`, superseded by TabDPT-Turbo) is the reference case. Not a way to park a model
        that merely fails.
    """

    model_cls: type
    search_space: Callable
    method_metadata: MethodMetadata
    pip_extra: tuple[str, ...] = field(default_factory=tuple)
    prefetch_weights: Callable[[], Iterable[str | Path] | Mapping[str, str | Path] | str | Path | None] | None = None
    training_data: TrainingData | None = None
    superseded: bool = False
