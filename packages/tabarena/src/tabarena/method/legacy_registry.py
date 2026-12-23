"""Methods of TabArena's registries (``models/<key>/info.py``, ``systems/<key>/info.py``) as entries a run can build."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from tabarena.method.registry import MethodEntry

if TYPE_CHECKING:
    from tabarena.models._model_info import ModelInfo
    from tabarena.systems._system_info import SystemInfo


def entry_from_model_registry(name: str) -> MethodEntry | None:
    """The model ``name`` of the model registry with its ordered config list, or ``None`` when it has none.

    A model whose registry entry is a config-system (``MethodMetadata.config_system``) is one in the entry.
    """
    from tabarena.models.utils import get_model_info_from_name

    try:
        info = get_model_info_from_name(name)
    except (KeyError, ValueError):
        return None
    generator, metadata = info.search_space, info.method_metadata
    portfolio = metadata is not None and metadata.is_config_system
    return MethodEntry(name=name, cls=generator.model_cls, configs=_Configs(generator), config_system=portfolio)


def entry_from_registries(name: str) -> MethodEntry | None:
    """The model or the system ``name`` of TabArena's registries, or ``None`` when neither registry holds it."""
    entry = entry_from_model_registry(name)
    if entry is None:
        from tabarena.systems._method import entry_from_system_registry

        entry = entry_from_system_registry(name)
    return entry


def info_from_registries(name: str) -> ModelInfo | SystemInfo | None:
    """What TabArena's registries state about the model or the system ``name``; ``None`` when neither holds it."""
    from tabarena.models.utils import get_model_info_from_name
    from tabarena.systems import get_system_registry

    try:
        return get_model_info_from_name(name)
    except (KeyError, ValueError):
        return get_system_registry().get(name)


class _Configs:
    """The ordered config list of a search space: the manual configs, then random ones, drawn on request."""

    def __init__(self, generator) -> None:
        self.generator = generator
        self._drawn: list[dict] = []

    def _draw(self, random: int) -> list[dict]:
        """The manual configs and ``random`` random ones, or as many as the search space holds when it holds fewer."""
        from autogluon.core.searcher.exceptions import ExhaustedSearchSpaceError

        def drawn(count: int) -> list[dict] | None:
            try:
                return self.generator.generate_all_configs_lst(num_random_configs=count)
            except ExhaustedSearchSpaceError:
                return None

        logger = logging.getLogger("autogluon.core.searcher.local_random_searcher")
        level = logger.level
        logger.setLevel(logging.ERROR)  # the searcher warns on every draw that finds the space exhausted
        try:
            configs = drawn(random)
            if configs is not None:
                return configs
            low, high, configs = 0, random, drawn(0)  # the manual configs are always there
            while high - low > 1:
                middle = (low + high) // 2
                found = drawn(middle)
                if found is None:
                    high = middle
                else:
                    low, configs = middle, found
            return configs
        finally:
            logger.setLevel(level)

    def __call__(self, position: int) -> dict:
        manual = len(self.generator.manual_configs)
        if position >= len(self._drawn):
            self._drawn = [dict(c) for c in self._draw(max(0, position + 1 - manual))]
        if position >= len(self._drawn):
            raise IndexError(f"{self.generator.name} has {len(self._drawn)} configs; there is no config {position}.")
        config = dict(self._drawn[position])
        for key in ("ag_args", "ag_args_ensemble", "ag_args_fit"):  # naming and bagging belong to the run
            config.pop(key, None)
        return config
