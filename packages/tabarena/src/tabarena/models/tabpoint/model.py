from __future__ import annotations

import contextlib
import logging
import os
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from autogluon.common.utils.pandas_utils import get_approximate_df_mem_usage
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

logger = logging.getLogger(__name__)

#: The Hugging Face repository of the TabPOINT weights (one checkpoint for classification and regression; gated).
HF_REPO = "kingofabs/tabpoint"
#: The commit of :data:`HF_REPO` the weights are read from, pinned so the checkpoint never changes with the
#: repository's branches or tags. Bump deliberately, with a note on what changed.
HF_REVISION = "97c8abd80ea18dcf620a88a8ed96cd61d463cf42"
#: Set to ``1`` to let a GPU fit run without FlashAttention-4 (PyTorch's own attention kernel: the same predictions
#: up to half-precision rounding, slower on long tables). Unset, the warm-up or the process's first GPU fit stops with
#: an error when FlashAttention-4 is missing or has failed, because the entry's timings and its fits of the largest
#: tables within the time limits are measured with it.
ALLOW_PLAIN_ATTENTION_ENV = "TABPOINT_ALLOW_PLAIN_ATTENTION"
#: Set to ``1`` to let a GPU run continue when ``torch.compile`` does not work in the environment (the library then runs the
#: network uncompiled: the same predictions up to half-precision rounding, slower on tables of 150,000 to 3,000,000 cells).
#: Unset, the untimed warm-up stops with an error, because the entry's timings are measured with the compiled network.
ALLOW_UNCOMPILED_ENV = "TABPOINT_ALLOW_UNCOMPILED"
#: A bag whose first fit is given at least this many seconds reads a large table with the full protocol (8 views,
#: 12 rounds) in place of the size rule's 4 views and 10 rounds. Under the 16 hours a BeyondArena campaign gives its
#: medium and large tables the first of eight folds gets about 5,000 s. Under TabArena's hour it gets about 300 s,
#: and the refit of that bag is given the hour itself, which stays below this bound too.
FULL_READING_FROM_SECONDS = 4000
#: A table wider than this is read in column subsets by the library and keeps the size rule: the full protocol on the
#: widest one-million-row tables would come close to the 16 hours.
WIDE_COLUMNS = 500


def weights() -> str:
    """What the library loads: the pinned Hub commit (``repository@commit``)."""
    return f"{HF_REPO}@{HF_REVISION}"


class TabPOINTModel(AbstractTorchModel):
    """TabPOINT: a tabular foundation model for classification and regression, trained only on synthetic tables.

    One network serves both tasks. It reads a table cell by cell: a trunk of shared blocks alternates attention
    over the rows of a column and over the columns of a row, with the test rows reading the training rows only,
    and a point readout turns a test row's attention over the training rows' targets into its prediction (class
    probabilities, or the weighted mean of the training targets for regression).

    Prediction follows the fixed protocol of the ``tabpoint`` package, which has no hyperparameters: 8 views of
    the table are averaged (each view its own transform of the numeric columns and, after the first, its own
    order of every categorical column's codes) over 12 rounds of the shared blocks; a large table (at least
    30,000 training rows and 1,000,000 cells, or at least 4,000,000 cells) is read with 4 views and 10 rounds;
    more than 10 classes go through error-correcting output codes
    inside the package; a table wider than 500 columns and above 2,000,000 cells is read in 8 random 500-column
    subsets; with more than 100,000 training rows the views rotate over disjoint shards of the rows. Nothing is
    tuned, validated or selected on the training rows, and the protocol is deterministic.

    ``fit`` trains no weights and runs no forward pass: it keeps the training rows as the context, so
    ``predict`` runs the training and test rows through the network together. There is no training loop: of
    ``X_val`` only its row count is used and ``y_val`` is unused, and ``time_limit`` only decides how a large table
    is read (both under "Size rules" below). Predictions are inductive: the test rows do not attend to each other,
    no statistic is fit on them, and each view's order of a categorical column's codes is drawn from the training
    rows alone. A forward pass that does not fit the GPU is repeated with half the test rows per pass (the context
    is never reduced), which leaves the predictions unchanged.

    Execution: on a GPU the wrapper switches on the library's two speed options (``torch.compile`` for the network's
    round on tables of at least 150,000 cells; FlashAttention-4 for long attention calls), which change predictions
    by half-precision rounding only. The entry's timings are measured with both, and the model's extra installs
    FlashAttention-4. It is checked once per process, before the first timed GPU fit: the warm-up, whose pass runs
    FlashAttention-4, or else the process's first GPU fit stops with an error that names the fix when the kernel is
    missing or has failed (``TABPOINT_ALLOW_PLAIN_ATTENTION=1`` runs on PyTorch's own kernel). After that check a
    FlashAttention-4 call that fails inside a fit is the library's documented fallback: it warns once, the process
    continues on PyTorch's own kernel, the wrapper logs it, and no later fit is stopped by it. The declared ``warmup``
    compiles the round once, untimed, on a fixed synthetic table (data-independent: no task data, no random
    numbers); a table that needs another specialization of the compiled round still compiles it inside its timed fit.
    When that warm-up compilation fails, ``torch.compile`` does not work in the environment, and the warm-up stops
    with an error that names the usual causes (``TABPOINT_ALLOW_UNCOMPILED=1`` continues uncompiled). Inside a timed
    fit a failed compilation is the library's own fallback: it warns once and runs uncompiled.

    Size rules: the library reads very large tables with fewer views and rounds (its documented rule), so that eight
    fits of a table stay within an hour. Where the time limit leaves room, the wrapper asks the library for the full
    protocol on these tables too: the first fit of a bag decides from the time limit it is given
    (``FULL_READING_FROM_SECONDS``), and the other folds and the refit of the bag read the table in the same way.
    Tables wider than 500 columns keep the size rule. Under the same condition on the time limit, decided by the
    same first fit, the wrapper switches on the library's ``more_rows``: a table that one pass of the network can not
    hold is then read with more rows per pass (the library's documented rule, by the table's size alone). Every fit
    of a bag is told the row count of the whole training
    table (the fold's rows plus the validation rows it is handed), so that the size rules see one table; nothing else
    of ``X_val`` is used. The choice depends on the table's shape and the time limit only, never on data.

    The wrapper declares no ``shared_weights``: the library keeps the network in a per-process cache keyed by
    the checkpoint and the device, so the fold and refit children of one process build it once and the fitted
    estimator pickles without it; the warm-up's dummy fit fills the cache untimed.

    Codebase: https://github.com/rgklab/tabpoint
    Weights: https://huggingface.co/kingofabs/tabpoint (gated)
    License: PolyForm Noncommercial 1.0.0 (code), CC BY-NC 4.0 (weights); non-commercial
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = ({"repo": HF_REPO, "commit": HF_REVISION, "files": ("model.safetensors", "config.json")},)
    ag_key = "TA-TABPOINT"
    ag_name = "TA-TabPOINT"
    ag_priority = 65
    seed_name = "random_state"

    _supported_problem_types: ClassVar[list[str]] = [BINARY, MULTICLASS, REGRESSION]
    #: One fold at a time, and a refit on the full data instead of the bag: same quality for an
    #: in-context model, one context at inference.
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,  # pretrained and deterministic: the fold models are the refit that predicts
    }
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 1
    gpu_strongly_recommended = True

    warmup_modules: ClassVar[tuple[str, ...]] = (
        "tabpoint",
        "tabpoint._impl.protocol",
        "tabpoint._impl.predict",
        "tabpoint._impl.trunk",
        "tabpoint._impl.long_tables",
        "tabpoint._impl.compiled",
        "safetensors.torch",
        "scipy.stats",
    )

    #: The package's reading mode: "default" is the protocol of the reported results.
    mode: ClassVar[str] = "default"
    #: Whether this process has passed its one check of FlashAttention-4 (:meth:`_require_flash_attention`).
    _flash_attention_checked: ClassVar[bool] = False
    #: Whether this process has logged that the library fell back to PyTorch's own attention kernel.
    _fallback_logged: ClassVar[bool] = False
    #: How each bag of this process reads large tables, set by the bag's first fit: {(bag folder, rows, columns): choice}.
    _bag_readings: ClassVar[dict[tuple[str, int, int], str]] = {}
    #: Whether each bag of this process reads more rows per pass (``more_rows``), set by the bag's first fit.
    _bag_more_rows: ClassVar[dict[tuple[str, int, int], bool]] = {}

    _num_cpus: int = 1

    def _preprocess(self, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """AutoGluon's preprocessing; the library reads numeric, boolean and ``category`` columns and missing values as they are."""
        return super()._preprocess(X, **kwargs)

    @staticmethod
    def _speed_options(device: str) -> None:
        """The library's execution options of the reported results; they change predictions by half-precision rounding only.

        On a GPU: ``torch.compile`` for the network's round on tables of at least 150,000 cells, and FlashAttention-4
        for long attention calls. Both act on a GPU only, so a CPU fit sets nothing. Set before the network is
        loaded; idempotent.
        """
        if str(device).startswith("cpu"):
            return
        import tabpoint

        tabpoint.set_speed_options(compile=True, flash_attention_from=2048)

    @classmethod
    def _require_flash_attention(cls, device: str) -> None:
        """Once per process, before its first timed GPU fit: stop when FlashAttention-4 is missing or has failed.

        The check reads the library's own status: ``"on"``, ``"not installed"`` (the package does not import) or
        ``"failed"`` (a call failed on this GPU and the library fell back). The warm-up calls this after its pass has
        run FlashAttention-4, and a process without a warm-up calls it at its first GPU fit. Once the check has
        passed it is not repeated: a call that fails later is the library's documented fallback
        (:meth:`_log_fallback`), and the fits that follow in the process run on PyTorch's own kernel.
        """
        if cls._flash_attention_checked:
            return
        if str(device).startswith("cpu") or os.environ.get(ALLOW_PLAIN_ATTENTION_ENV) == "1":
            return
        import tabpoint

        state = tabpoint.speed_status()["flash_attention"]
        if state != "on":
            raise RuntimeError(
                f"TabPOINT: FlashAttention-4 is {state} in this environment. The entry's timings, and its fits of the "
                "largest tables within the time limits, are measured with it. Install the model's extra "
                "(`tabarena[tabpoint]` lists it; `pip install flash-attn-4==4.0.0b44`), or set "
                f"{ALLOW_PLAIN_ATTENTION_ENV}=1 to run on PyTorch's own attention kernel (the same predictions up to "
                "half-precision rounding, slower on long tables)."
            )
        TabPOINTModel._flash_attention_checked = True

    @classmethod
    def _log_fallback(cls, device: str) -> None:
        """Log, once per process, that a FlashAttention-4 call failed and the library fell back to PyTorch's own kernel."""
        if cls._fallback_logged or str(device).startswith("cpu"):
            return
        import tabpoint

        if tabpoint.speed_status()["flash_attention"] == "failed":
            TabPOINTModel._fallback_logged = True
            logger.warning(
                "TabPOINT: a FlashAttention-4 call failed in this process; the library fell back to PyTorch's own "
                "attention kernel for the rest of it (the same predictions up to half-precision rounding, slower on "
                "long tables)."
            )

    @classmethod
    def warmup(cls, *, problem_type=None, num_cpus=None, num_gpus=None, hyperparameters=None) -> None:
        """Untimed, data-independent: build the network and compile its round once (see the class docstring).

        Skipped without a GPU (the library compiles on the GPU only); ``num_gpus=None`` (unknown at warm-up) means a
        GPU if CUDA is available. The warm-up pass compiles the round and runs FlashAttention-4 once, so an
        environment where either does not work is reported here, before the first timed fit.
        """
        from tabarena.models.warmup import device_for_num_gpus

        if device_for_num_gpus(num_gpus, default_num_gpus=cls.default_num_gpus) != "cuda":
            return
        import tabpoint

        cls._speed_options("cuda")
        tabpoint.warm_up(weights(), "cuda")
        cls._require_flash_attention("cuda")
        cls._require_compile()

    @staticmethod
    def _require_compile() -> None:
        """Stop the warm-up when ``torch.compile`` does not work in this environment, unless the environment allows it.

        Called once, after the warm-up pass has compiled the network's round: the library's status is then ``"on"``
        or ``"failed"`` (the compilation raised and the library fell back). A timed fit never calls this, so a table
        whose own specialization fails to compile still runs uncompiled with the library's warning.
        """
        if os.environ.get(ALLOW_UNCOMPILED_ENV) == "1":
            return
        import tabpoint

        if tabpoint.speed_status()["compile"] == "failed":
            raise RuntimeError(
                "TabPOINT: torch.compile does not work in this environment (the warm-up's compilation failed), and the "
                "entry's timings are measured with the compiled network. The usual causes: triton is not installed, a "
                "C compiler or the interpreter's Python headers are missing, or the compilation caches are not writable "
                f"(TORCHINDUCTOR_CACHE_DIR, TRITON_CACHE_DIR). Fix the environment, or set {ALLOW_UNCOMPILED_ENV}=1 to "
                "run uncompiled (the same predictions up to half-precision rounding, slower on tables of 150,000 to "
                "3,000,000 cells)."
            )

    def _large_tables(self, time_limit: float | None, rows: int, columns: int) -> str:
        """``"full"`` or ``"rule"``: how this fit's bag reads a large table (see the class docstring).

        The first fit of a bag decides and the bag's other fits follow it, so a time limit that changes from fold to
        fold, or is absent at the refit, does not change the reading within a bag.
        """
        bag = (os.path.dirname(os.path.normpath(self.path)), int(rows), int(columns))
        readings = TabPOINTModel._bag_readings
        if bag not in readings:
            roomy = time_limit is None or time_limit >= FULL_READING_FROM_SECONDS
            readings[bag] = "full" if roomy and columns <= WIDE_COLUMNS else "rule"
            limit = "no time limit" if time_limit is None else f"a time limit of {time_limit:.0f} s"
            reading = "the full protocol" if readings[bag] == "full" else "the size rule"
            logger.log(20, f"\tTabPOINT reads large tables by {reading} ({limit} at the bag's first fit)")
        return readings[bag]

    def _more_rows(self, time_limit: float | None, rows: int, columns: int) -> bool:
        """Whether this fit's bag reads more rows per pass on tables that one pass can not hold (``more_rows``).

        As for the full protocol, the first fit of a bag decides from the time limit it is given and the bag's other
        fits follow it.
        """
        bag = (os.path.dirname(os.path.normpath(self.path)), int(rows), int(columns))
        decided = TabPOINTModel._bag_more_rows
        if bag not in decided:
            decided[bag] = time_limit is None or time_limit >= FULL_READING_FROM_SECONDS
            limit = "no time limit" if time_limit is None else f"a time limit of {time_limit:.0f} s"
            logger.log(20, f"\tTabPOINT more_rows={decided[bag]} ({limit} at the bag's first fit)")
        return decided[bag]

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        time_limit: float | None = None,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ):
        from tabpoint import TabPOINTClassifier, TabPOINTRegressor, load_weights

        device = self._resolve_fit_device(num_gpus=num_gpus)
        self._speed_options(device)
        self._require_flash_attention(device)
        self._num_cpus = num_cpus
        # The whole training table's row count: a bag's fold is handed the rows it holds out as X_val.
        rule_rows = len(X) + (len(X_val) if X_val is not None else 0)
        X = self.preprocess(X, y=y, is_train=True)

        params = {k: v for k, v in self._get_model_params().items() if v is not None}
        params.pop("random_state", None)  # the protocol is deterministic: there is nothing to seed
        large_tables = params.pop("large_tables", None) or self._large_tables(time_limit, rule_rows, X.shape[1])
        self.params_trained["large_tables"] = large_tables  # a refit made from this fit reads the table in the same way
        more_rows = params.pop("more_rows", None)
        if more_rows is None:
            more_rows = self._more_rows(time_limit, rule_rows, X.shape[1])
        self.params_trained["more_rows"] = bool(more_rows)  # the refit follows the bag here too
        params.update(
            mode=self.mode,
            checkpoint=weights(),
            device=device,
            rule_rows=rule_rows,
            large_tables=large_tables,
            more_rows=bool(more_rows),
        )
        estimator = TabPOINTRegressor if self.problem_type == REGRESSION else TabPOINTClassifier
        self.model = estimator(**params)
        with self._torch_threads():
            load_weights(self.model.checkpoint, device)  # a cache miss builds the network inside the timed fit
            self.model.fit(X, y.to_numpy())

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        X = self.preprocess(X, **kwargs)
        try:
            with self._torch_threads():
                if self.problem_type == REGRESSION:
                    return self.model.predict(X)
                proba = self.model.predict_proba(X)
        finally:
            self._log_fallback(self.model.device)
        # A fold can miss a class; put each column at its label's position.
        out = np.zeros((len(X), self.num_classes), dtype=np.float32)
        out[:, np.asarray(self.model.classes_, dtype=int)] = proba
        return self._convert_proba_to_unified_form(out)

    @contextlib.contextmanager
    def _torch_threads(self):
        """Run torch work (the network build and the forward passes) on the fit's CPU budget.

        Restores torch's thread count afterwards.
        """
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(max(1, int(self._num_cpus)))
        try:
            yield
        finally:
            torch.set_num_threads(previous)

    def _set_default_params(self):
        # The rule for very wide tables with a few dozen rows is off, as in the package (it is a setting of
        # benchmarks of spectra, where such tables are the norm).
        self._set_default_param_value("column_subsets_below_rows", 0)

    def prepare_for_inference(self) -> None:
        """Untimed, idempotent: have the network in the library's cache on this model's device. Touches no data."""
        if self.model is None:
            return
        from tabpoint import load_weights

        self._speed_options(self.model.device)
        load_weights(self.model.checkpoint, self.model.device)

    def get_device(self) -> str:
        import torch

        return torch.device(self.model.device).type

    def _set_device(self, device: str):
        # The network lives in the library's per-process cache, keyed by the checkpoint and the device; the
        # estimator only names the device it predicts on.
        self.model.device = device

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def _estimate_memory_usage_static(cls, *, X: pd.DataFrame, **kwargs) -> int:
        """The network and its buffers (under 0.2 GB in float32), torch and CUDA, plus the copies of the training rows.

        The estimator keeps the training frame; a prediction encodes it once in float32 and builds each view's
        transform of it in float64 before moving it to the GPU. 6x the frame covers these.
        """
        baseline = 4e9
        return int(baseline + 6 * get_approximate_df_mem_usage(X).sum())

    @classmethod
    def prefetch_weights(cls) -> list[Path]:
        """Download the pinned weights and config into the Hugging Face cache and return their paths."""
        from pathlib import Path

        from huggingface_hub import hf_hub_download

        return [
            Path(hf_hub_download(HF_REPO, filename, revision=HF_REVISION))
            for filename in ("model.safetensors", "config.json")
        ]
