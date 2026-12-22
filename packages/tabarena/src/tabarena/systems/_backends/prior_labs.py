"""Prior Labs' API, shared by the systems that call it with tabpfn-client (``tabpfn_plus``, ``tabpfn_thinking``).

``PriorLabsAPISystemModel`` holds the key handling, the retried client calls, the predictions and the recorded
metadata; a system only builds the client's estimator for a task. ``PRIOR_LABS_METADATA`` holds the ``MethodMetadata``
fields every Prior Labs system shares.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata

# What every system served through the API declares: the API runs on GPUs and cannot be inspected (tag
# closed-source-api); none uses an LLM, so `with-llm` does not apply. The terms of service govern its use.
PRIOR_LABS_METADATA = dict(
    compute="gpu",
    organization="Prior Labs",
    license="Proprietary (hosted API; Prior Labs terms of service)",
    commercial_use=False,
    tags=("closed-source-api",),
)

# The key is the client's own variable, read at call time, so a run never carries a credential in its config.
_KEY_ENV = "TABPFN_TOKEN"
_MAX_ATTEMPTS = 3

#: HTTP statuses a call is repeated after (timeouts, rate limits, server errors); any other error fails at once.
_TRANSIENT_STATUS = (408, 429, 500, 502, 503, 504)


def _is_transient(exc: BaseException) -> bool:
    """Whether a failed client call is worth repeating.

    The client raises its retryable errors for 408 / 502 / 503 / 504, a ``StreamedServerError`` with the status for a
    failure after the response started, and a plain ``RuntimeError`` naming ``[HTTP <status>]`` for any other status
    on its synchronous paths (429 and 500 among them).
    """
    import httpx
    from tabpfn_client.errors import (
        CappedRetryableServerError,
        EmptyResponseError,
        RetryableServerError,
        StreamedServerError,
    )

    if isinstance(exc, (RetryableServerError, CappedRetryableServerError, EmptyResponseError, httpx.TransportError)):
        return True
    if isinstance(exc, StreamedServerError):
        return exc.status_code in _TRANSIENT_STATUS
    return type(exc) is RuntimeError and any(f"[HTTP {status}]" in str(exc) for status in _TRANSIENT_STATUS)


class PriorLabsAPISystemModel(ExternalSystemModel):
    """A system served through Prior Labs' API and called with the official client, ``tabpfn-client``.

    A subclass builds the client's ``TabPFNClassifier`` / ``TabPFNRegressor`` for the task in ``_make_estimator``. The
    fit uploads the training features and the target, under its real name (``target_name``); ``predict`` /
    ``predict_proba`` upload the test features alone and return the server's predictions. A test set larger than one
    request accepts is split by the client (tabpfn-client 0.11.2 and later) over several requests against the same
    fit, with the rows of a group in one request when the estimator has a ``group_col``. Classification labels held as
    Python objects of one non-string type (integers in an ``object`` column) are converted to that type before the
    fit, as the client accepts no other ``object`` labels than strings. The hardware is the provider's, so
    ``num_cpus`` / ``num_gpus`` / ``memory_limit`` are not forwarded.

    The key is read from ``TABPFN_TOKEN`` at fit time and handed to the client with ``set_access_token``, so a token
    cached by an earlier ``interactive_login`` is never used. The endpoint is the client's default (the public API);
    ``TABPFN_CLIENT_API_URL`` overrides it. The client skips the upload of a table the server already holds unless
    ``TABPFN_CLIENT_DEDUP_DATASETS=false``, which a benchmark run sets in its environment. The client bounds each
    request (``TABPFN_CLIENT_TIMEOUT``) and each wait for a background job (the server's poll timeout), and retries
    its own requests. On top, a call that ends in a transport error or a 5xx / 429 the client gave up on is repeated,
    up to ``_MAX_ATTEMPTS`` calls in all, with a growing pause; any other error fails at once. A repeated prediction
    sends the whole test set again, every request of a split one included.
    """

    warmup_modules: ClassVar[tuple[str, ...]] = ("tabpfn_client",)
    #: The system's name in error messages.
    api_name: ClassVar[str]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._estimator = None
        self._task_inputs: dict = {}
        self._api_calls: list[dict] = []

    def _make_estimator(
        self,
        estimator_cls: type,
        X: pd.DataFrame,
        *,
        eval_metric: Scorer,
        validation_metadata: ValidationMetadata,
        time_limit: float | None,
        random_state: int,
    ):
        """The client estimator for this task, with ``self._task_inputs`` set to the task arguments it was given."""
        raise NotImplementedError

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
        key = os.environ.get(_KEY_ENV, "").strip()
        if not key:
            raise RuntimeError(f"{self.api_name} needs its API key in the {_KEY_ENV} environment variable.")
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor, set_access_token

        set_access_token(key)
        y = y.rename(target_name)
        if validation_metadata.grouping_context == "none":  # the prediction frame has no group column then
            on = validation_metadata.group_on
            X = X.drop(columns=[c for c in ([on] if isinstance(on, str) else list(on or [])) if c in X.columns])
        if problem_type != "regression" and y.dtype == object:
            y = y.infer_objects()
        self._estimator = self._make_estimator(
            TabPFNRegressor if problem_type == "regression" else TabPFNClassifier,
            X,
            eval_metric=eval_metric,
            validation_metadata=validation_metadata,
            time_limit=time_limit,
            random_state=0 if random_state is None else int(random_state),
        )
        self._call("fit", len(X), lambda: self._estimator.fit(X, y))
        return self

    def _call(self, what: str, rows: int, call: Callable[[], object]) -> object:
        """Run one client call, repeating it after a transient failure (see the class docstring)."""
        failure, start, attempt = None, time.monotonic(), 1
        while True:
            try:
                out = call()
            except Exception as exc:
                if not _is_transient(exc):
                    raise
                failure = f"{type(exc).__name__}: {str(exc)[:300]}"
                if attempt < _MAX_ATTEMPTS:
                    time.sleep(30 * attempt)
                    attempt += 1
                    continue
                self._record(what, rows, attempt, start, failure)
                raise RuntimeError(f"{self.api_name} {what} failed after {attempt} attempts: {failure}") from exc
            self._record(what, rows, attempt, start, failure)
            return out

    def _record(self, what: str, rows: int, attempts: int, start: float, failure: str | None) -> None:
        self._api_calls.append(
            {"call": what, "rows": rows, "attempts": attempts, "wall_s": time.monotonic() - start, "failure": failure},
        )

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        # The regressor's default output, the mean of the predictive distribution, is the RMSE-optimal point.
        pred = self._call("predict", len(X), lambda: self._estimator.predict(X))
        return pd.Series(np.asarray(pred), index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        proba = self._call("predict_proba", len(X), lambda: self._estimator.predict_proba(X))
        return pd.DataFrame(np.asarray(proba, dtype=float), index=X.index, columns=list(self._estimator.classes_))

    def get_metadata(self) -> dict:
        """What the API reported about the fit and the last prediction, and each call, for ``results.pkl``.

        ``model_path`` is the model sent and ``api_task_inputs`` the task arguments the estimator got on top of it;
        ``api_fit_s`` / ``api_predict_s`` lift the server-side fit and prediction times out of the client's
        ``get_timings()`` (summed over the requests of a split prediction); ``api_server_info`` is what the server
        returned with the last prediction, which pins the version of the service that produced a result, and
        ``api_version`` its ``package_version``, which processing checks is the same across a run's results.
        """
        from tabpfn_client import __version__ as client_version

        est = self._estimator
        timings = est.get_timings() if est is not None else {}
        server_info = None if est is None else getattr(est, "_last_meta", None)
        return {
            "client": f"tabpfn-client {client_version}",
            "model_path": None if est is None else est.model_path,
            "api_task_inputs": self._task_inputs,
            "api_model_id": None if est is None else str(getattr(est, "model_id_", None)),
            "api_timings": timings,
            "api_fit_s": (timings.get("fit") or {}).get("fit_s"),
            "api_predict_s": (timings.get("predict") or {}).get("predict_s"),
            "api_server_info": server_info,
            "api_version": (server_info or {}).get("package_version"),
            "api_calls": self._api_calls,
        }

    def cleanup(self):
        self._estimator = None
