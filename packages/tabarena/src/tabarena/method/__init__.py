"""Methods: what a run fits, a model through AutoGluon or a system, behind one interface."""

from __future__ import annotations

from tabarena.method.context import FitContext
from tabarena.method.estimator import TabArenaEstimator
from tabarena.method.registry import (
    Method,
    MethodEntry,
    Runner,
    build,
    build_method,
    explain_item,
    method_entry,
    preload,
    register_method,
)
from tabarena.method.report import FitReport, Fitted, Validation
from tabarena.method.settings import (
    MethodSettings,
    ModelSpec,
    class_settings,
    largest_fit_rows,
    settings_of,
    split_config,
)
from tabarena.method.system import SystemMethod
from tabarena.method.weights import HubWeights

__all__ = [
    "FitContext",
    "FitReport",
    "Fitted",
    "HubWeights",
    "Method",
    "MethodEntry",
    "MethodSettings",
    "ModelSpec",
    "Runner",
    "SystemMethod",
    "TabArenaEstimator",
    "Validation",
    "build",
    "build_method",
    "class_settings",
    "explain_item",
    "largest_fit_rows",
    "method_entry",
    "preload",
    "register_method",
    "settings_of",
    "split_config",
]
