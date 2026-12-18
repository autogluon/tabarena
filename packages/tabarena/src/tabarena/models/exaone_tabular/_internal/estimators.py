"""Scope AutoGluon's process-wide loader hooks to the Arena subclasses."""

from __future__ import annotations

from exaonetabular import EXAONETabularClassifier, EXAONETabularRegressor


class ArenaClassifier(EXAONETabularClassifier):
    _strict_warmup = True


class ArenaRegressor(EXAONETabularRegressor):
    _strict_warmup = True
