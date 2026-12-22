from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

from tabarena.models.kumo_tabular.model import to_signed_integers

if TYPE_CHECKING:
    import pandas as pd

#: Hugging Face commits of the released checkpoints, pinned so a push to a repository never changes the
#: benchmarked weights. Keys are neuralk-oss's model names.
HF_REPOS: dict[str, str] = {"seldon": "Neuralk-AI/seldon", "seldon-mini": "Neuralk-AI/seldon-mini"}
HF_REVISIONS: dict[str, str] = {
    "seldon": "290b8e3e6f3d5748c02d2414742cc4b4f9ac01d3",
    "seldon-mini": "67d1672fa193a82d9bf5a3b8f921fa5c9587c280",
}

#: The checkpoint of each task in a repository (neuralk-oss's ``HUB_CHECKPOINTS`` suffix).
_TASK_SUFFIX = {BINARY: "classifier", MULTICLASS: "classifier", REGRESSION: "regressor"}


def signed_categories(X: pd.DataFrame) -> pd.DataFrame:
    """``X`` with the unsigned integer categories of its category columns as ``int64`` (``float64`` above its range).

    The library builds a column's category values as a tensor of the categories' dtype, and its categorical
    shuffle indexes that tensor (``category[permutation.argsort()]``), which torch does not implement for
    ``uint32`` on CUDA: cooking_time_1m, delivery_eta_1m and maps_router_eta_1m have category columns with
    ``uint32`` categories. The codes, the order of the categories and their values are unchanged.
    """
    import pandas as pd

    casts = {}
    for column, dtype in X.dtypes.items():
        if isinstance(dtype, pd.CategoricalDtype) and dtype.categories.dtype.kind == "u":
            categories = dtype.categories
            fits = len(categories) == 0 or categories.max() <= np.iinfo(np.int64).max
            casts[column] = X[column].cat.rename_categories(categories.astype("int64" if fits else "float64"))
    return X.assign(**casts) if casts else X


#: Context cells (rows x columns, over all members) above which the error-correcting output codes of a table with more
#: classes than the network's head run one code task per forward pass instead of all at once: the library's own
#: rule for running members one at a time (``neuralk_oss.inference._inference.MEMBER_BATCH_CELLS``).
ECOC_TASK_CELLS = 400_000
_SPLIT_KEY = "tabarena_ecoc_tasks_split"


def patch_ecoc_tasks() -> None:
    """Run the code tasks of sdm's ``ECOC`` one per forward pass on a large context (idempotent).

    Above ``max_classes`` (10) classes, ``ECOC.forward`` expands the context to its 8 code tasks and passes them
    through the network together, so a table of 11 classes needs eight times the memory of one member:
    force_2020_well_well_log_and_lithofacies (973k rows, 11 classes, 200k rows per member) ran out of the
    96 GB of an RTX PRO 6000 in the fit, where tables of up to 7 classes on the same context took 16 to 26 GB.
    The tasks are independent along the batch dimension, so one per pass gives the same scores up to float
    rounding. The codebook and the scoring are the library's; each task records and replays its own cache.
    """
    import torch
    from sdm.cache import Cache
    from sdm.models import ecoc

    if getattr(ecoc.ECOC.forward, "_tabarena_split", False):
        return
    original = ecoc.ECOC.forward

    def forward(self, model, x, y, *, num_classes, num_members=1, cache=None, generator=None, **kwargs):
        replaying = cache is not None and cache.is_replaying
        split = (
            cache[_SPLIT_KEY] if replaying and _SPLIT_KEY in cache else (not replaying and x.numel() > ECOC_TASK_CELLS)
        )
        if num_classes <= self.max_classes or not split:
            return original(
                self,
                model,
                x,
                y,
                num_classes=num_classes,
                num_members=num_members,
                cache=cache,
                generator=generator,
                **kwargs,
            )
        if replaying:
            codebook = cache["ecoc_codebook"]
        elif num_members == 1:
            codebook = self._draw_codebook(num_classes, x.device, generator)
        else:
            codebook = torch.stack([self._draw_codebook(num_classes, x.device, generator) for _ in range(num_members)])
        if cache is not None and not replaying:
            cache["ecoc_codebook"] = codebook
            cache[_SPLIT_KEY] = True
        T = codebook.size(-2)
        if codebook.dim() == 2:
            y = codebook.index_select(dim=1, index=y.reshape(-1)).view(T, *y.shape)
        else:
            E = codebook.size(0)
            y = (
                codebook.gather(dim=-1, index=y.long().reshape(E, 1, -1).expand(E, T, -1))
                .view(E, T, *y.shape[1:])
                .movedim(1, 0)
            )
        parts = []
        for task in range(T):
            if cache is not None:
                key = ("ecoc_model", task)
                if not replaying:
                    cache[key] = Cache()
                kwargs["cache"] = cache[key]
            parts.append(model(x=x.expand(1, *x.shape), y=y[task : task + 1], **kwargs))
        logits = torch.cat(parts, dim=0)
        if codebook.dim() == 2:
            index = codebook.view(T, *(1,) * (logits.dim() - 2), num_classes)
        else:
            index = codebook.movedim(1, 0).reshape(T, E, *(1,) * (logits.dim() - 3), num_classes)
        scores = logits.log_softmax(dim=-1).gather(dim=-1, index=index.expand(*logits.shape[:-1], num_classes))
        active = index != self.max_classes - 1
        return scores.masked_fill(~active, 0).sum(dim=0) / active.sum(dim=0)

    forward._tabarena_split = True
    forward._tabarena_original = original
    ecoc.ECOC.forward = forward


@dataclass
class FittedSeldon:
    """The shared network next to the fitted classifier or regressor, whose estimator holds it only during a call.

    AutoGluon's shared-weights pickle finds the network by identity in the fitted state but treats a
    ``torch.nn.Module`` as one unit, and the library's estimator (``SeldonICL``) is a module holding the
    network as a submodule. Kept here, the network is left out of the pickle and put back from the
    registry on load; :func:`_attached` attaches it before the library runs.
    """

    network: Any
    estimator: Any


def _attached(fitted: FittedSeldon):
    """The fitted classifier or regressor with the shared network attached to its estimator."""
    fitted.estimator.estimator.model = fitted.network
    return fitted.estimator


def _detach(fitted: FittedSeldon) -> None:
    fitted.estimator.estimator.model = None


class SeldonModel(AbstractTorchModel):
    """Seldon: Neuralk-AI's pretrained in-context-learning tabular foundation model.

    A thin pass-through to ``neuralk_oss.SeldonClassifier`` and ``neuralk_oss.SeldonRegressor``:
    ``from_pretrained(<name>)`` builds either with the released model's packaged config for its task
    (ensemble size, per-member preprocessing recipe, context size, float16 autocast on CUDA; for regression
    also the quantiles' clamp to the training target's range), ``fit`` keeps the training table as context,
    ``predict_proba`` classifies the query rows against it and, for regression, ``predict`` returns the mean
    of the predicted quantiles. Both tasks come from one Hugging Face repository per model, a checkpoint each.
    The wrapper hands the library AutoGluon's preprocessed frame (unsigned integer columns cast to signed),
    the fit's seed and its device, sets torch's thread count to ``num_cpus``, and gives a class a bagged
    fold did not see a zero column.

    Paper: Seldon — Technical Report (https://technical-report.neuralk.ai/seldon-technical-report.pdf)
    Codebase: https://pypi.org/project/neuralk-oss/ (weights: https://huggingface.co/Neuralk-AI/seldon,
        https://huggingface.co/Neuralk-AI/seldon-mini)
    Authors: Neuralk-AI
    License: code under Apache-2.0, weights under the Seldon Research and Evaluation License
    (non-commercial research and internal evaluation; gated on Hugging Face).

    An in-context-learning model without a training loop, so ``X_val`` / ``y_val`` and ``time_limit`` are
    unused, like in the other foundation-model wrappers.
    """

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = (
        {
            "repo": HF_REPOS["seldon"],
            "commit": HF_REVISIONS["seldon"],
            "files": ("config.json", "seldon-*.safetensors"),
        },
    )
    ag_key = "TA-SELDON"
    ag_name = "TA-Seldon"
    ag_priority = 65
    seed_name = "random_state"
    _supported_problem_types: ClassVar[list[str]] = [BINARY, MULTICLASS, REGRESSION]
    default_num_gpus = 1
    default_resources_physical_cores_only = True
    minimum_num_gpus = 1
    _default_ag_args_ensemble_extra: ClassVar[dict] = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,  # pretrained: the fold models are the refit that predicts
    }
    warmup_modules: ClassVar[tuple[str, ...]] = ("sdm", "neuralk_oss")
    #: One network per checkpoint, revision and device per process, loaded by the library's own loader.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader="neuralk_oss.model:Seldon.from_pretrained", key=("name_or_path", "revision")
    )
    #: The two models are registered separately; each owns its ``share_weights`` class setting.
    class_settings_per_subclass = True
    #: The members' context cache stays on the CPU, from which ``predict_proba`` streams it; AutoGluon pins it on load.
    pin_tensors_on_load: ClassVar[bool] = True

    #: The released model this class runs (neuralk-oss's model name).
    model_name: ClassVar[str] = "seldon"

    def _fit(self, X: pd.DataFrame, y: pd.Series, num_cpus: int = 1, num_gpus: int = 0, **kwargs):
        import torch
        from neuralk_oss import Seldon, SeldonClassifier, SeldonRegressor

        from tabarena.models.warmup import configure_cuda_allocator

        configure_cuda_allocator(pinned_cache=True)
        patch_ecoc_tasks()
        X = self.preprocess(X, y=y)
        device = self._resolve_fit_device(num_gpus)
        regression = self.problem_type == REGRESSION
        # What ``SeldonClassifier.from_pretrained(<name>)`` (``SeldonRegressor``'s) does, with the network loaded
        # through the shared loader: the packaged config's settings, then the constructor on the loaded network.
        network = Seldon.from_pretrained(
            f"{self.model_name}-{_TASK_SUFFIX[self.problem_type]}",
            revision=HF_REVISIONS[self.model_name],
            device=device,
        )
        settings = {
            **_packaged_settings(self.model_name, regression=regression),
            "device": device,
            "random_state": self.random_seed if isinstance(self.random_seed, int) else 0,
        }
        estimator = (SeldonRegressor if regression else SeldonClassifier)(network, **settings)
        self.model = FittedSeldon(network=network, estimator=estimator)
        self._num_cpus = num_cpus
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(num_cpus)
            estimator.fit(X, y)
        finally:
            torch.set_num_threads(previous_threads)
            _detach(self.model)

    def _predict_proba(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        import torch

        patch_ecoc_tasks()  # a fit with split code tasks replays them split
        X = self.preprocess(X, **kwargs)
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(self._num_cpus)
            estimator = _attached(self.model)
            if self.problem_type == REGRESSION:
                # The mean of the members' quantiles.
                return estimator.predict(X)
            proba = estimator.predict_proba(X)
        finally:
            torch.set_num_threads(previous_threads)
            _detach(self.model)
        # A bagged fold can miss a class; its column stays 0.
        predictions = np.zeros((len(X), self.num_classes), dtype=np.float32)
        predictions[:, np.asarray(self.model.estimator.classes_, dtype=int)] = proba
        return self._convert_proba_to_unified_form(predictions)

    def _preprocess(self, X: pd.DataFrame, **kwargs) -> pd.DataFrame:
        return signed_categories(to_signed_integers(super()._preprocess(X, **kwargs)))

    def get_device(self) -> str:
        param = next(self.model.network.parameters(), None)
        return str(param.device) if param is not None else "cpu"

    def _set_device(self, device: str):
        """Move the shared network and the fitted classifier or regressor (their ``to``).

        The members' context cache stays in pinned CPU memory, from which ``predict_proba`` streams it.
        """
        try:
            _attached(self.model).to(device)
        finally:
            _detach(self.model)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}

    @classmethod
    def warmup(cls, *, num_gpus: float | None = None, **kwargs) -> None:
        """Configure the CUDA allocator before the CUDA context exists, then create that context.

        The allocator reads ``PYTORCH_CUDA_ALLOC_CONF`` when it first runs, so this runs before the
        generic torch layer of ``warmup_model_cls`` and calls :func:`warmup_torch` itself (idempotent).
        """
        from tabarena.models.warmup import configure_cuda_allocator, warmup_torch

        configure_cuda_allocator(pinned_cache=True)
        warmup_torch(cuda=None if num_gpus is None else num_gpus > 0)

    @classmethod
    def prefetch_weights(cls) -> list:
        """Download the pinned checkpoint into the Hugging Face cache; return its local directory."""
        from huggingface_hub import snapshot_download

        return [
            snapshot_download(
                HF_REPOS[cls.model_name],
                revision=HF_REVISIONS[cls.model_name],
                allow_patterns=["config.json", f"{cls.model_name}-*.safetensors"],
            )
        ]


def _packaged_settings(model_name: str, *, regression: bool = False) -> dict:
    """The released model's packaged config (``neuralk_oss/configs/<name>[-regressor].yaml``), as ``from_pretrained`` reads it.

    Developer fix: neuralk-oss 0.3.0 reads the packaged config only inside ``from_pretrained``, which also loads
    the network, so the wrapper calls the private ``_read_config`` to load the network through the shared loader.
    The library could expose the settings publicly, or take a prebuilt network in ``from_pretrained``. Re-check
    this function whenever the pin moves.
    """
    from neuralk_oss.inference._inference import _CONFIGS, _read_config

    settings = _read_config(_CONFIGS / f"{model_name}{'-regressor' if regression else ''}.yaml")
    settings.pop("checkpoint", None)
    return settings


class SeldonMiniModel(SeldonModel):
    """Seldon-Mini: the smaller released checkpoint, run by the same wrapper as Seldon."""

    #: The Hub commit a TabArena-v0.2 run reads the weights from (``tabarena.method.weights``).
    hub_weights = (
        {
            "repo": HF_REPOS["seldon-mini"],
            "commit": HF_REVISIONS["seldon-mini"],
            "files": ("config.json", "seldon-mini-*.safetensors"),
        },
    )
    ag_key = "TA-SELDON-MINI"
    ag_name = "TA-Seldon-Mini"
    model_name = "seldon-mini"
