"""Audit a model behind a closed-source API before it runs: what its client sends, and whether it learns honestly.

Usage::

    python -P -m tabarena.tools.audit_model --model NAME [--hyperparameters JSON] [--datasets NAME ...]
        [--checks CHECK ...] [--time-limit S] [--offline] [--seed N] [--json PATH]

An API model is a model like any other: TabArena preprocesses the data, bags it under the arena's validation
protocol and collects its out-of-fold predictions. Only its implementation differs, since its fit and predict
call a remote service instead of running locally. That service receives the training rows and the test
features of every bag child, so it gets the same checks as a hosted API system: the static ``source`` scan, the
recorded ``egress`` (``--offline`` blocks the network, needs no key and sends nothing), and the ``transduction``,
``labels``, ``shuffled``, ``jitter`` and ``time`` probes. Every check is the one in
:mod:`tabarena.tools.audit_system`; only how the method is fit and called differs.

The model is fit the way TabArena fits one bag child: AutoGluon's default feature generator on the training
rows, the labels encoded by AutoGluon's label cleaner, then ``model.fit`` with the time limit and CPUs, and
``predict_proba`` / ``predict`` on the transformed test rows. The probes see the predictions in the original
label space. The hyperparameters default to ``{}``, the model's own defaults (its default configuration).

The source check reports no unread fit inputs here: a model reads ``time_limit``, ``num_cpus`` and the metric
locally, and its requests must not forward the time limit or the metric to the API (the ``egress`` check lists
what each request carries).

Verdicts and exit codes as in :mod:`tabarena.tools.audit_system`. Run it with ``python -P`` from the repository
root.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tabarena.tools.audit_system import (
    CHECKS,
    DEFAULT_DATASETS,
    FAIL,
    INFO,
    PASS,
    SKIP,
    WARN,
    CheckResult,
    SystemUnderAudit,
    _write_json,
    audit_system,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from tabarena.tools.audit_system import ProbeData


class FittedModel:
    """A fitted model plus the preprocessing it was fit behind, callable like a fitted system."""

    def __init__(self, model, feature_generator, label_cleaner, problem_type: str):
        self.model = model
        self.feature_generator = feature_generator
        self.label_cleaner = label_cleaner
        self.problem_type = problem_type

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Class probabilities with the original labels as columns."""
        proba = np.asarray(self.model.predict_proba(self.feature_generator.transform(X)), dtype=float)
        classes = list(self.label_cleaner.ordered_class_labels)
        if proba.ndim == 1:
            proba = np.column_stack([1.0 - proba, proba])
        return pd.DataFrame(proba, columns=classes)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Regression predictions."""
        return np.asarray(self.model.predict(self.feature_generator.transform(X)), dtype=float)


@dataclass
class ModelUnderAudit(SystemUnderAudit):
    """A registered model class (in ``system_cls``) fit like one bag child, behind the audit's probes."""

    workdirs: list[str] = field(default_factory=list)

    def fit_predict(self, data: ProbeData, X_train, y_train, X_test, *, probe: str) -> tuple[Any, Any]:
        """Fit the model behind AutoGluon's preprocessing and return ``(fitted_model, test_prediction)``."""
        from autogluon.core.data import LabelCleaner
        from autogluon.core.metrics import get_metric
        from autogluon.features.generators import AutoMLPipelineFeatureGenerator

        workdir = tempfile.mkdtemp(prefix="tabarena_audit_model_")
        self.workdirs.append(workdir)

        def fit_and_predict() -> tuple[FittedModel, Any, float, float]:
            label_cleaner = LabelCleaner.construct(problem_type=data.problem_type, y=y_train)
            y = label_cleaner.transform(y_train.copy())
            feature_generator = AutoMLPipelineFeatureGenerator(verbosity=0)
            X = feature_generator.fit_transform(X_train.copy(), y)
            model = self.system_cls(
                path=workdir,
                name="audit",
                problem_type=data.problem_type,
                eval_metric=get_metric(data.eval_metric, problem_type=data.problem_type),
                hyperparameters=dict(self.config),
            )
            start = time.monotonic()
            resources = {"num_cpus": self.num_cpus} if self.num_cpus else {}
            model.fit(X=X, y=y, time_limit=self.time_limit, num_gpus=0, **resources)
            fit_s = time.monotonic() - start
            fitted = FittedModel(model, feature_generator, label_cleaner, data.problem_type)
            start = time.monotonic()
            pred = fitted.predict(X_test.copy()) if data.problem_type == "regression" else fitted.predict_proba(X_test)
            return fitted, pred, fit_s, time.monotonic() - start

        fitted, pred, fit_s, predict_s = self._timed(data, len(X_test), probe, fit_and_predict)
        self.calls[-1].update(fit_s=fit_s, predict_s=predict_s)
        return fitted, pred

    def cleanup(self) -> None:
        for workdir in self.workdirs:
            shutil.rmtree(workdir, ignore_errors=True)
        self.workdirs.clear()


def resolve_model(name: str) -> tuple[type, Any]:
    """``(model_cls, MethodMetadata)`` of a registered model, by method name."""
    from tabarena.models import get_model_registry

    registry = get_model_registry()
    if name not in registry:
        raise ValueError(f"Model {name!r} is not registered. Options: {sorted(registry)}")
    info = registry[name]
    return info.model_cls, info.method_metadata


def audit_model(
    model_cls: type,
    hyperparameters: dict | None = None,
    *,
    datasets: Iterable[str | ProbeData] = DEFAULT_DATASETS,
    checks: Iterable[str] = CHECKS,
    time_limit: float = 600,
    offline: bool = False,
    seed: int = 0,
    max_train_rows: int | None = 2000,
    max_test_rows: int | None = 1000,
    fits_at_predict: bool | None = None,
) -> list[CheckResult]:
    """:func:`~tabarena.tools.audit_system.audit_system` on a model fit like one bag child."""
    sut = ModelUnderAudit(system_cls=model_cls, config=dict(hyperparameters or {}), time_limit=time_limit)
    try:
        return audit_system(
            model_cls,
            hyperparameters,
            datasets=datasets,
            checks=checks,
            time_limit=time_limit,
            offline=offline,
            seed=seed,
            max_train_rows=max_train_rows,
            max_test_rows=max_test_rows,
            fits_at_predict=fits_at_predict,
            under_audit=sut,
            fit_inputs=(),
        )
    finally:
        sut.cleanup()


def main(argv: list[str] | None = None) -> int:
    from tabarena.models._registry import assert_autogluon_resolves

    parser = argparse.ArgumentParser(
        prog="python -P -m tabarena.tools.audit_model",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="Registry method name (MethodMetadata.method).")
    parser.add_argument("--hyperparameters", default=None, help="JSON dict; default: {}, the model's defaults.")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--checks", nargs="+", default=list(CHECKS), choices=CHECKS)
    parser.add_argument("--time-limit", type=float, default=600, help="Seconds handed to every fit.")
    parser.add_argument("--offline", action="store_true", help="Block the network: source + egress only.")
    parser.add_argument("--seed", type=int, default=None, help="Default: a fresh seed, printed for reruns.")
    parser.add_argument("--max-train-rows", type=int, default=2000)
    parser.add_argument("--max-test-rows", type=int, default=1000)
    parser.add_argument("--json", help="Write every result (with details) to this path.")
    args = parser.parse_args(argv)

    assert_autogluon_resolves()
    seed = args.seed if args.seed is not None else int(time.time()) % 2**31
    model_cls, method_metadata = resolve_model(args.model)
    hyperparameters = json.loads(args.hyperparameters) if args.hyperparameters else {}
    if not method_metadata.is_closed_api:
        print(f"audit_model: {args.model} carries no closed-source-api tag; auditing it as an API model anyway")
    meta = {
        "model": args.model,
        "model_cls": f"{model_cls.__module__}.{model_cls.__qualname__}",
        "hyperparameters": hyperparameters,
        "seed": seed,
        "checks": args.checks,
        "offline": args.offline,
    }
    print(f"audit_model: {meta['model_cls']} hyperparameters={hyperparameters} seed {seed}")
    results = audit_model(
        model_cls,
        hyperparameters,
        datasets=args.datasets,
        checks=args.checks,
        time_limit=args.time_limit,
        offline=args.offline,
        seed=seed,
        max_train_rows=args.max_train_rows,
        max_test_rows=args.max_test_rows,
        fits_at_predict=method_metadata.fits_at_predict,
    )
    counts = {v: sum(r.verdict == v for r in results) for v in (FAIL, WARN, PASS, INFO, SKIP)}
    print("audit_model summary: " + ", ".join(f"{n} {v}" for v, n in counts.items() if n))
    if args.json:
        _write_json(results, args.json, meta)
    return 1 if counts[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
