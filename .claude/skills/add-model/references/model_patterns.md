# Model Implementation Patterns for TabArena

Reference patterns for the `add-model` skill. These are annotated templates based on real implementations in the codebase.

Every model lives in a single folder at `packages/tabarena/src/tabarena/models/{ModelKey}/` with this layout:

```
tabarena/models/{ModelKey}/
  __init__.py    # re-exports gen_{ModelKey}, {ModelKey}_info, {ModelKey}_method_metadata
  model.py       # the AutoGluon wrapper class
  hpo.py         # ConfigGenerator + search space
  info.py        # ModelInfo + MethodMetadata
  _internal/     # (optional) hand-written helper modules
  _vendor/       # (optional) verbatim upstream code
```

---

## Model wrapper template (`model.py`)

Full template for the AutoGluon wrapper. Adapt based on model type.

```python
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from autogluon.common.utils.resource_utils import ResourceManager
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel
# For CPU/sklearn models use instead:
# from autogluon.core.models import AbstractModel

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


class {ClassName}Model(AbstractTorchModel):
    """{ModelName}: {doc_url}.

    Paper: {paper_title}
    Authors: {authors}
    Codebase: {github_url}
    License: {license}
    """

    ag_key = "TA-{MODEL_KEY_UPPER}"   # e.g. "TA-TABPFN-2.6"
    ag_name = "TA-{ModelName}"         # e.g. "TA-TabPFN-2.6"
    ag_priority = 65
    seed_name = "random_state"

    # --- AutoGluon 1.6 declarative config: attributes, not method overrides ---
    _supported_problem_types = ["binary", "multiclass", "regression"]
    # GPU models only: count physical cores, take one CUDA GPU, and require a whole GPU
    # per fit. Drop all three for a CPU model (0 is the inherited default).
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 1
    # sequential_local avoids crashes when weights are not pre-downloaded and folds fit in
    # parallel. Foundation / pre-trained models ALSO set refit_folds (see the note below);
    # from-scratch NNs (TabM, RealMLP) omit it. Every model sets vary_seed_across_folds: False
    # for a pre-trained model, True for a model trained on the data (see the note below).
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }

    def _fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        time_limit: float | None = None,
        num_cpus: int = 1,
        num_gpus: int = 0,
        **kwargs,
    ):
        import torch

        available_num_gpus = ResourceManager.get_gpu_count_torch(cuda_only=True)
        if num_gpus > available_num_gpus:
            raise AssertionError(
                f"Fit specified to use {num_gpus} GPU, but only {available_num_gpus} "
                "CUDA GPUs are available. Please activate CUDA or switch to CPU usage.",
            )
        device = "cuda" if num_gpus != 0 else "cpu"
        if (device == "cuda") and (not torch.cuda.is_available()):
            raise AssertionError(
                "Fit specified to use GPU, but CUDA is not available on this machine. "
                "Please switch to CPU usage instead.",
            )

        from {pip_module} import {Classifier}, {Regressor}

        if self.problem_type in ["binary", "multiclass"]:
            model_cls = {Classifier}
        elif self.problem_type == "regression":
            model_cls = {Regressor}
        else:
            raise AssertionError(f"Unsupported problem_type: {self.problem_type}")

        hps = self._get_model_params()

        self.model = model_cls(
            **hps,
            device=device,
        )

        # If model needs a validation split and none is provided:
        if X_val is None:
            from autogluon.core.utils import generate_train_test_split
            X, X_val, y, y_val = generate_train_test_split(
                X=X, y=y, problem_type=self.problem_type,
                test_size=0.33, random_state=0,
            )

        X = self.preprocess(X, y=y)
        if X_val is not None:
            X_val = self.preprocess(X_val)

        self.model.fit(X=X, y=y, X_val=X_val, y_val=y_val)

    def _set_default_params(self):
        default_params = {
            # Add model-specific defaults here
        }
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def get_device(self) -> str:
        return self.model.device

    def _set_device(self, device: str):
        self.model.to(device)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}
```

Note what is *not* in that body. Problem types, resources, minimum resources and ensemble args
are declared as class attributes at the top of the class (see the next section), and the
memory-estimate capability is derived rather than declared.

> **Foundation models: set `refit_folds=True` in `_default_ag_args_ensemble_extra`.** Every
> pre-trained / in-context-learning wrapper (TabPFN, TabICL, LimiX, TabDPT, SAP-RPT-OSS,
> OrionMSP, TabSwift, ...) sets `refit_folds=True` *alongside*
> `fold_fitting_strategy: "sequential_local"`. A TFM has no train loop, so after bagging it
> refits a single model on all the data — much faster to score, at parity with the bagged
> ensemble. **Do not ship a TFM wrapper with only `sequential_local`** (a recurring miss).
> From-scratch NNs (TabM, RealMLP) intentionally omit it and set `can_refit_full=False`.

> **Every model: set `vary_seed_across_folds` in `_default_ag_args_ensemble_extra`.** `False` for a
> pre-trained model: its seed decides how the data is presented to it (preprocessing, context and
> estimator draws), so with one seed per bag the fold models are the refit that predicts and the
> validation predictions track the test predictions. `True` for a model trained on the data: each
> fold model is a training run of its own, and a seed per fold lets the bag average over seed noise.
> Also `True` for a foundation model that is fine-tuned per fold and not refit (Mitra-v2,
> TabSTAR-v1.1, iLTM): its bag predicts. This is the model's default: a config that sets the value overrides it, as the benchmark
> bundles' seed policy does today. `tests/tabarena/models/test_registry.py` fails for a model that
> does not declare it.

#### Context caches: only in the refit model

With `refit_folds=True`, AutoGluon fits the eight fold models for their out-of-fold predictions, drops
each one after its single predict call (`save_bag_folds=False`, the saved fold directory is a stub with
`model = None`), and keeps only the refit model. A library that caches the fitted context (a KV cache,
TabPFN's `fit_mode="fit_with_cache"`, Kumo Tabular's `fit`) therefore helps only the refit model; in a
fold model the cache costs host memory and transfers for one predict call. Expose the library's switch
as a hyperparameter and set it per role in the default config in `hpo.py`; AutoGluon applies
`ag.refit_hyperparameters` to the refit child it builds (autogluon/autogluon#5878), so no flag or
`_is_refit` check is needed in the wrapper:

```python
def default_config() -> dict:
    """The context cache only for the refit model, which serves every later prediction."""
    return {"cache_context": False, "ag.refit_hyperparameters": {"cache_context": True}}

gen_mymodel = ConfigGenerator(model_cls=MyModel, search_space={}, manual_configs=[default_config()])
```

Keep the cached and the uncached path equivalent (the same predictions up to floating-point rounding)
and test it, as `tests/tabarena/models/kumo_tabular/test_model.py` does after a save/load round trip.
Keep whatever the uncached path stores on `self.model`, not on the wrapper, so a dropped fold model
drops it. Then estimate the refit model's cache for the largest tables of both arenas: it stays in host
memory and is saved with the model, so it has to fit the workers' disk (128 GB on the SkyPilot pool)
and stay below the persist guard (40% of RAM) or the timed inference loads it from disk. Kumo Tabular
keeps about 12 KB per context row per ensemble member, plus a per-column part, multiplied by the ECOC
tasks of a many-class head (autogluon/tabarena#641). A cache that writes into the network also turns
off weight sharing for that fit (`disabled_by`, see "Shared pretrained weights"), so the refit model
then loads its own copy.

Measure the saved model against that estimate on the library's GPU code path, since CPU fits often
take another one (FTFM prefills its eight views in one batch on CUDA; force it on the CPU with
`view_batch_size=8`). AutoGluon writes each tensor storage once and whole (see below), so a cache kept
as slices of one batched tensor saves the batch once, which is its own size when the slices together
cover the batch. A slice that keeps a much larger tensor alive, such as one row of a batch whose
other rows are dropped, still saves all of it: copy it into its own storage after `fit`
(`tensor.clone()`, bit-exact), mark that as a developer fix and ask the library to do it upstream.
`audit_pickle` (below) reports the tensor file's growth per training row to compare with the estimate.

Keep the cache out of the pickle. Even a pickle the size of its cache costs the run: AutoGluon
pickles the model inside the timed fit, once in memory to size it (`_get_pickled_size`) and once to
disk to save the refit model, and TabArena times the whole fit by the wall clock. A cache inside
`model.pkl` is therefore copied on every dataset. Seldon's first wrapper kept its estimator's cache
there (786 KB per training row on the CPU path, 8 members): the run trained at 1.7x its real time at
the median, predicted at 1.2x, and ran out of RAM on GiveMeSomeCredit's 100k rows (autogluon/tabarena#701).

AutoGluon handles tensors itself. `AbstractModel.save` writes every torch tensor of the model with
`torch.save` to `model_tensors.pt` beside `model.pkl` (one copy per storage, written to a temporary
file and swapped in), `load` reads them back, and `_get_pickled_size` counts each storage's bytes
without serializing it. A cache held as torch tensors on the fitted estimator needs no wrapper code.
A cache kept on the CPU and streamed to the GPU at predict time should sit in pinned memory; one class
attribute has `load` copy each storage from the mapped tensor file straight into pinned memory when
CUDA is available (`models/kumo_tabular/model.py` and `models/seldon/model.py`). torch rounds every
pinned block up to a power of two and keeps freed blocks, so a cache of tens of GB can pin up to
twice its size; `configure_cuda_allocator(pinned_cache=True)` from `tabarena.models.warmup`, called
in the wrapper's `warmup` classmethod and at the start of `_fit`, stops that for large blocks:

```python
class MyModel(AbstractTorchModel):
    pin_tensors_on_load: ClassVar[bool] = True

    @classmethod
    def warmup(cls, *, num_gpus: float | None = None, **kwargs) -> None:
        from tabarena.models.warmup import configure_cuda_allocator, warmup_torch

        configure_cuda_allocator(pinned_cache=True)
        warmup_torch(cuda=None if num_gpus is None else num_gpus > 0)
```

What still reaches `model.pkl` is state the pickle does not see as tensors: a cache kept as NumPy
arrays, or tensors behind a library's own `__getstate__` or `__reduce__` that turns them into bytes.
Keep the first as torch tensors; the second needs a developer fix in the wrapper and an issue
upstream. Check the result with `python -P -m tabarena.tools.audit_pickle --model <Method>`: it fits
the model on 200 and 400 synthetic rows, reports how much `model.pkl` and `model_tensors.pt` grow per
training row, and flags a `model.pkl` that grows by more than 16x the table's own bytes per row,
mostly through tensors (Seldon's first wrapper on an AutoGluon that pickled tensors: 786,544 B per row
against a 49 B row). It warns when the installed AutoGluon still keeps tensors in the pickle. Growth
without tensors, such as LightGBM's or a random forest's nodes, is reported as `NOTE`; it is a finding
only when it is an in-context cache held in NumPy.

### Declare config as class attributes (AutoGluon 1.6)

AutoGluon 1.6 replaced a set of override methods with class attributes. Declare the attribute;
do not override the method. Only `_supported_problem_types` is enforced (AutoGluon's
`FitHelper.verify_model` raises on the old override, so `pytest -m models -k <Model>` fails),
but the whole table is the current convention and a new wrapper should follow all of it.

| Do not override | Declare instead |
|---|---|
| `supported_problem_types()` | `_supported_problem_types = [...]` |
| `_get_default_auxiliary_params()` | `_default_auxiliary_params_extra = {...}` |
| `_get_default_ag_args_ensemble()` | `_default_ag_args_ensemble_extra = {...}` |
| `_get_default_resources()` | `default_resources_physical_cores_only` + `default_num_gpus` |
| `get_minimum_resources()` | `minimum_num_gpus` (+ `gpu_required` if the model cannot run on CPU) |

The two `_extra` dicts are merged base-most class first, so a subclass wins over its parent.
That covers the common `super()` + `.update({...})` shape; keep the method only when the body
genuinely needs the parent's resolved value (for example
`refit_folds=parent.pop("refit_folds", True)`) or branches on state. Overriding still works at
runtime for every row except the first, so an inherited wrapper you have not converted is not
broken, just old.

`_default_auxiliary_params_extra` gains a typo guard the override never had: `verify_model`
checks every declared key against the known auxiliary params and fails on an unknown one. A
misspelled key in an overridden `_get_default_auxiliary_params` is silently ignored instead.

**Memory estimation is derived, not declared.** Do not write
`_class_tags() -> {"can_estimate_memory_usage_static": ...}`; AutoGluon reads whether the class
implements `_estimate_memory_usage_static`. And do not write an `_estimate_memory_usage` that
just forwards to the static estimate — that is the base-class default. So the whole memory story
for a new model is: implement `_estimate_memory_usage_static` (and it is on), or don't (and it is
off). Keep `_class_tags` only for other tags, e.g. TabM's `reset_torch_threads`.

**Never mutate `self.params` or `self.params_aux` after construction.** They are resolved
configuration; mutation warns in AutoGluon 1.6 and raises in 1.7. If `_fit` computes a value that
a later call needs, store it on the instance and override the getter. The
`TabPFNv26Model._max_batch_size_resolved` + `_get_max_batch_size()` pair in
`models/tabpfnv2_5/model.py` is the in-repo example; AutoGluon's own pattern references are
`AbstractModel.temperature_scalar` and `AbstractModel._get_max_batch_size`.

### Choosing `AbstractTorchModel` vs `AbstractModel`

`AbstractTorchModel` exists **only** to provide torch device management — `get_device()` /
`_set_device()` are abstract, and its load path calls `torch.cuda.is_available()` / builds a
`torch.device(...)` (so a non-torch device string like `"gpu"` crashes it). Pick the base class by
*framework*, not by whether the model uses a GPU:

- **Torch model (GPU or CPU NN):** `AbstractTorchModel`. Implement `get_device()` + `_set_device()`.
- **Non-torch model that still runs on GPU** (JAX/Flax like TabFM, or any library that places itself
  on the device via `CUDA_VISIBLE_DEVICES` / `jax.devices()`): use **`AbstractModel`**, add the GPU
  *resource* methods (below), and do **not** implement `get_device`/`_set_device`. `xrfm/model.py`
  is a GPU model on `AbstractModel`; `tabfm/model.py` is the JAX example.
- **Pure CPU / sklearn-like:** `AbstractModel`.

### GPU model on `AbstractModel` (non-torch) variant

A GPU model that is **not** torch-based inherits `AbstractModel` and keeps the GPU *resource* methods
but omits `get_device`/`_set_device`. The compute device is selected by the library / the process
environment (e.g. `jax.devices()` honoring `CUDA_VISIBLE_DEVICES`), not by AutoGluon:

```python
from autogluon.common.utils.resource_utils import ResourceManager
from autogluon.core.models import AbstractModel

class {ClassName}Model(AbstractModel):
    ag_key = "TA-{MODEL_KEY_UPPER}"
    ag_name = "TA-{ModelName}"
    ag_priority = 65
    seed_name = "random_state"

    _supported_problem_types = ["binary", "multiclass", "regression"]
    default_resources_physical_cores_only = True
    default_num_gpus = 1
    minimum_num_gpus = 1
    # refit_folds=True for foundation models (see note above); drop it for from-scratch NNs.
    # vary_seed_across_folds: False for foundation models, True for from-scratch models.
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }

    def _fit(self, X, y, num_cpus=1, num_gpus=0, **kwargs):
        # Validate GPU availability against the actual backend (e.g. jax), not torch.
        # Load the (pre-trained) model, build the sklearn-style wrapper, fit.
        ...

    def _more_tags(self): return {"can_refit_full": True}
    # NOTE: no get_device / _set_device — those are AbstractTorchModel-only.
```

### CPU/sklearn model variant

For models without GPU support, use `AbstractModel` instead and remove GPU-related methods:

```python
from autogluon.core.models import AbstractModel

class {ClassName}Model(AbstractModel):
    ag_key = "TA-{MODEL_KEY_UPPER}"
    ag_name = "TA-{ModelName}"
    ag_priority = 65
    seed_name = "random_state"
    _supported_problem_types = ["binary", "multiclass", "regression"]
    # CPU model: no GPU attributes. Set this only if the library benchmarks better on
    # physical cores (most GBDTs and NNs do); leave it off to count logical cores.
    default_resources_physical_cores_only = True

    def _fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        time_limit=None,
        num_cpus=1,
        num_gpus=0,
        **kwargs,
    ):
        # See "The _fit contract" section below — use X_val/y_val, time_limit, and
        # num_cpus rather than ignoring them. This skeleton only shows the minimum.
        from {pip_module} import {ModelClass}
        hps = self._get_model_params()
        hps["n_jobs"] = num_cpus  # wire the CPU budget to the library's thread arg
        self.model = {ModelClass}(**hps)
        X = self.preprocess(X, y=y)
        self.model.fit(X=X, y=y)

    def _set_default_params(self):
        default_params = {}
        for param, val in default_params.items():
            self._set_default_param_value(param, val)

    def _more_tags(self) -> dict:
        return {"can_refit_full": True}
```

---

## The `_fit` contract: use what TabArena hands you

> These rules come straight from real PR review feedback. They are the
> mistakes new wrappers most often make. `_fit` receives `X_val`, `y_val`, `time_limit`,
> `num_cpus`, and `num_gpus` — **use them**, don't ignore them and don't re-derive them. Read
> `models/realmlp/model.py` as the canonical GPU/CPU reference for all four.

### 1. Validation split — use the provided `X_val`/`y_val`, don't carve your own

TabArena has already split off a validation set for early stopping. If the wrapped library supports
early stopping with an eval set, pass `X_val`/`y_val` straight through. **Do not** let the library
auto-split a second holdout out of the training data, and **do not** call `generate_train_test_split`
when a val set was provided — both shrink the training data and hurt performance.

```python
eval_set = None
if X_val is not None and y_val is not None:
    X_val = self.preprocess(X_val)
    eval_set = (X_val, y_val)
# ... model.fit(X, y, eval_set=eval_set, ...)
```

Only generate a split yourself when `X_val is None` (see "Handling missing validation split" below).

The same applies to anything else fit on validation data. A hyperparameter search, an internal
cross-validation, or ensemble or candidate weights solved on rows held out of `X` run on the passed
`X_val` / `y_val` or not at all; a model submission may not carve its own split for them. A library
that does one inside its own `fit` goes to the maintainer before the wrapper is written (SKILL.md,
Step 1).

### 2. `num_cpus` / `num_gpus` — wire them to the library, never hardcode a default

The scheduler allocates a CPU/GPU budget and passes it into `_fit`. Route it to the library's
thread/device argument (e.g. RealMLP does `n_threads=num_cpus`). **Do not** set the thread count
(`thread_count=-1`, `n_jobs=-1`, …) as a default in `_set_default_params()` — that ignores the
budget and oversubscribes when folds run in parallel.

```python
params["thread_count"] = num_cpus   # set from the _fit arg, not _set_default_params
```

### 3. `time_limit` — honor it, with a little headroom

A wrapper that ignores `time_limit` is not fully TabArena-compatible. Pass the remaining budget to
the library (a `time_to_fit_in_seconds=...` argument, or a wall-clock early-stop callback) and
subtract the time already spent. Leave **~5% headroom** so prediction/cleanup finishes inside the
budget. RealMLP (`realmlp/model.py`, the `time_to_fit_in_seconds=time_limit - (time.time() - start_time)`
line) is the reference.

```python
start_time = time.time()
...
remaining = (time_limit - (time.time() - start_time)) * 0.95 if time_limit is not None else None
```

### 4. `random_state` — set `seed_name`, don't hardcode the seed

Set the class attribute `seed_name = "random_state"` (or whatever the library's seed kwarg is).
AutoGluon then injects the *framework* seed there so every model uses the same seeding strategy.
**Do not** hardcode `random_state=0` in `_set_default_params()`.

### 5. Leave *global* torch state unchanged — snapshot & restore in a `finally`

The model fit-test (`autogluon.core.testing.global_context_snapshot.GlobalContextSnapshot`) asserts
that `_fit` does **not** leak changes into global torch state — it guards
`torch.get_num_threads()`, `torch.backends.cudnn.{benchmark,deterministic,enabled}`, the TF32 flags,
and the default dtype. Many libraries mutate these as a side effect: `torch.set_num_threads(...)`,
or seeding helpers that set `torch.backends.cudnn.deterministic = True` (LightAutoML's
`seed_everything` does exactly this). If your wrapper (or the lib it calls) touches any guarded
field, snapshot it before fitting and restore it in a `finally`:

```python
original_num_threads = torch.get_num_threads()
original_cudnn_deterministic = torch.backends.cudnn.deterministic
try:
    ...  # build + fit the inner model (may call set_num_threads / seed_everything)
finally:
    torch.set_num_threads(original_num_threads)
    torch.backends.cudnn.deterministic = original_cudnn_deterministic
```

`models/denselight/model.py` is the reference. Symptom if you forget: the smoke test fails with
`AssertionError: Global context changed across operation: - torch_cudnn_deterministic changed`.

### 6. Predict inductively — a row's prediction depends only on the training data and that row

TabArena evaluates inductive learning. The prediction for a test row may use the training data
(`X`, `y`, and `X_val` / `y_val` for early stopping) and that row, and nothing else: the same row
predicted alone, inside the full test set, in another order or in batches of any size gets the same
prediction, up to floating-point rounding. Transductive prediction, where the rows being predicted
shape each other's predictions, is not allowed. Watch for:

- test rows that attend to each other, for example in-context models that put every test row into
  one attention pass instead of attending to the training rows only;
- statistics or transforms fit on the rows being predicted: a scaler, imputer, PCA or category
  vocabulary fit at predict time, batch statistics, `fit_transform` in the predict path;
- test-time training or adaptation on the unlabeled test rows, pseudo-labeling, or `X_test` passed
  into `fit` in any form (semi-supervised use);
- statistics inside the network over the whole train + query sequence, such as a count of valid
  features or a normalization over every row instead of the training rows;
- randomness whose stream depends on the number of rows: a draw sized by the rows that advances a
  global RNG, followed by random feature embeddings drawn from the same RNG without a generator.
  No value of another row reaches the prediction, but it changes with the batch size;
- per-row state carried across the rows being predicted, such as row hashes whose collisions are
  resolved over train + query, so two identical test rows get different inputs.

The last three hid in LimiX `977c3de` after its preprocessing had been fixed (autogluon/tabarena#720).

Conditioning on the training rows is inductive (that is what an in-context model's context is), and
so is splitting the test rows into chunks for memory, as long as each row's prediction does not
depend on its chunk. When a library offers a transductive mode, the wrapper uses its inductive mode;
when it has no inductive switch, ask the maintainer and the library's authors for one before the
wrapper is written (autogluon/tabarena#720). The check is cheap:
`python -P -m tabarena.tools.audit_transduction --model <Method>` fits the model on the CPU and
predicts probe rows alone, in batches of other sizes, next to decoy rows, after an identical copy and
at the end of the batch, and the probes that fail name the kind of cause. Run it on the CPU: float16
autocast and GPU kernels drift between batch sizes and hide small effects.

Why we require it:

- **Fairness across methods.** A method that uses the test rows at prediction time gains an
  advantage over the methods and baselines that predict purely inductively, and the comparison no
  longer reflects the models' quality.
- **Representativeness.** A transductive setup here gives the model the *entire* test set at once
  rather than a batch. Outside of Kaggle-style competitions this rarely matches real-world
  inference, where predictions are made on smaller batches as the data arrives. Benchmarking
  transductive learning properly needs a dedicated benchmark and a study of which test-time batch
  sizes are realistic; in our past investigations, many of the gains vanished once batches were cut
  to a realistic size (for example 1,000 rows).

Grouped tasks narrow the rule with the task's grouping context (TabArena-v0.2). Under `none` the
group is a split key and nothing more: a row's prediction depends on that row alone. Under
`all_rows` it may also depend on the rows of its own group that come in the same call, and under
`past_rows` on the rows of its own group up to its own time. Rows of other groups are never the
model's to read, a test side can hold only part of a group (which rows of the group are visible
changes, the rule does not), and the order of the rows in the call changes nothing. The default
`GroupContext` step already turns the allowed rows into features, so a model needs no group logic of
its own. A wrapper that reads `test.groups` or `test.time` itself (a system, or a model with native
group support) keeps to the same rule. A group name is no feature of the frames a model gets; a model
that wants the group as a feature reads the group key of the `GroupKey` step below, a hash of the name.
An outer split keeps a group on one side, so a name seen in training never comes back at test time. Watch for a
statistic over the whole test set (a group mean taken over every row, a rank or quantile over the
batch), an aggregate that reads later rows under `past_rows`, an order-dependent aggregate such as a
"last" value without a time that orders the group (the default step had one until GroupContext v2),
and an internal split that puts rows of one group on both sides. Certify's `respects_groups` gate
checks all of this on a toy whose groups carry signal, with the steps of a run:
`python -P -m tabarena.certify <Method> --tier fast --only respects_groups` (or `tabflow certify
--only respects_groups` on a machine with a GPU). It predicts a group, and half of it, next to
changing rows of other groups, its own other rows under `none`, its later rows under `past_rows`, the
same rows in another order, and the test groups renamed, and fails on a move above 0.01.

A group can be a feature when a model wants it. A library that takes the group of a row as an argument
(tabpfn's `group_col`) gets it through an entrant of the ledger, since no default pipeline holds the
step. The entrant adds the `GroupKey` step to its feature steps
(`DEFAULT_FEATURES.plus("group_key", GroupKey())`), which writes the column `__group_key__` on grouped
tasks whose rows have labels of their own: a hash of the group's name, the same at fit and at predict.
The wrapper states `uses_group_key = True` (AutoGluon then keeps the column for this class and drops it
for every other), finds the feature of special type `S_GROUP_KEY` in `_fit` and hands its name to the
library, as `TabPFN35Model._group_col` does. A pipeline with the step fails for a class that does not
read the key. Keep to the key alone: a library mode that computes over the rows of one predict call
(tabpfn's `APPEND_GROUP_AGGREGATES` and `POOL_GROUP_PREDICTIONS`) reads rows the grouping context `none`
withholds, and `GroupContext` already makes the aggregates where the context allows them. Since an outer
split keeps a group on one side, every test row names a group the fit did not see, so the key tells the
model which training rows belong together and nothing about a test row. The method's own certificate is
made without the step, so certify the entrant with its pipeline:
`python -P -m tabarena.contexts.tabarena_v0pt2.ledger certify <Entrant> --only respects_groups` (it runs
`tabarena.certify` with `pipeline=` the entrant's elements and keeps the certificate apart from the
method's own). Every part of `respects_groups` is a gate there except `fit_group_names` (a fit with the
names permuted), which is recorded only: another name hashes to another key, so a model that reads the
key moves with it, and the key says nothing a name says. `ledger status` names an entrant whose pipeline
replaces feature steps and that has no such certificate.

Temporal tasks and validation (TabArena-v0.2). The run hands a model its rows in a seeded random order,
named by ids that carry no order (`tabarena/run/row_ids.py`), so neither the index nor the row order tells
the time of a row. A time that dates the label is in `train.time` and never in the test rows; certify's
`label_time` gate fits the model on such a task. The default inner splits of a temporal task are blocks in
time. A model may validate otherwise, random folds included, through its own validation element: it is its
choice, and the record states the kind. Most runs give a model no
validation rows. A library that then holds out a random part of its training rows for early stopping
ignores the task's groups and time; its wrapper sets the class attribute `needs_validation = True`
(`# without X_val the fit holds out a random third of the training rows`, as TabM and ModernNCA do), and
the run refuses a pipeline without validation for it. Certify's `own_split` gate fits a model that does
not state it under `NoValidation` and fails when the AutoGluon or scikit-learn split helpers are called.

Transductive learning is an interesting direction, and we would like to support it in a separate
benchmark in the future. TabArena-v0.2 will include tests that check for this behavior, so model
developers can spot it early.

---

## Warm-up (untimed environment warm-up)

TabArena warms the environment before the timed fit (`tabarena.models.warmup.warmup_model_cls`):
an optional `warmup` classmethod, torch and the CUDA context for `AbstractTorchModel` subclasses,
the class's `warmup_modules`, the shared checkpoint weights of a foundation model, then a dummy fit
on synthetic data. Declare the lazy imports; write a classmethod only for what the layers cannot
express. Everything must be data-independent, and only the main job process and disk-backed caches
are warm (parallel-fold Ray workers are fresh processes).

```python
# Torch-backed model on AbstractModel: "torch" also creates the CUDA context.
# References: modernnca, xrfm.
warmup_modules: ClassVar[tuple[str, ...]] = ("torch", "somelib", "somelib.model")
```

```python
# Library with its own kernel pre-compilation (numba / JAX / custom kernels).
# Reference: chimeraboost (warmup() exists from chimeraboost>=0.14.1; pin the pip extra
# accordingly). Ask the user for the entry point + minimum version if the docs don't say.
@classmethod
def warmup(cls, **kwargs) -> None:
    """Pre-compile the library's kernels (disk-cached per environment)."""
    import somelib

    somelib.warmup()
```

The dispatch passes `problem_type` / `num_cpus` / `num_gpus` / `hyperparameters` as keyword
arguments; declare the ones you read, keep `**kwargs` for the rest. Dummy-fit opt-outs:
`warmup_dummy_fit = False`, `warmup_dummy_fit_kwargs`, and `cheap_hyperparameters` (merged over the
config; `smoke_configs.smoke_for` gives the same dict to the model smoke test).

Foundation models declare `shared_weights`; "Shared pretrained weights" below has the declaration
and the worked example.

Inference side: the exec model persists the fitted model around the predict timer and calls an
optional instance method `prepare_for_inference(self) -> None` on every persisted object, bagged
children included. The contract lives in `AbstractExecModel.pre_predict` (`exec_models/base.py`).

Verify with `python -P -m tabarena.tools.audit_warmup --model <Method>` from the repo root: the
timed fit and predict should import no new package (`new_packages=[]`).


## Shared pretrained weights (foundation models)

A bagged fit of an in-context model would build the same frozen network once per fold child and
once more for the refit child, inside the timed fit. Every foundation-model library builds its
network inside one call its `fit` makes: a method on the estimator (tabpfn
`_initialize_model_variables`, tabicl and tabldm `_load_model`), a module function (causilo
`load_hosted_model`, the vendored LimiX `load_model`) or a classmethod (`Tab2D.from_pretrained`,
`TabSTARModel.from_pretrained`). The wrapper declares that call and the inputs that decide which
network it builds; AutoGluon's `AbstractTorchModel` memoizes it per process (the mechanism lives in
`autogluon.core.models.abstract.shared_weights`, whose module docstring is the reference):

```python
from __future__ import annotations

from typing import ClassVar

from autogluon.core.models.abstract import SharedWeights
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel


class {ClassName}Model(AbstractTorchModel):
    ag_key = "TA-{MODEL_KEY_UPPER}"
    ag_name = "TA-{ModelName}"
    ...

    #: The library builds its network inside ``_load_model``, which ``fit`` calls; one build per
    #: checkpoint and device per process. A key-value cache writes into the network, so that
    #: configuration builds its own.
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader=("somelib:SomeClassifier._load_model", "somelib:SomeRegressor._load_model"),
        key=("checkpoint_version", "model_path"),
        disabled_by=("kv_cache",),
    )
    #: Knobs that make the warm-up's dummy fit cheap without touching the network.
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}

    def _fit(self, X, y, num_cpus=1, num_gpus=0, **kwargs):
        from somelib import SomeClassifier

        device = self._resolve_fit_device(num_gpus)
        hps = self._get_model_params()
        # Unchanged: the library estimator, constructed and fit as the library documents.
        self.model = SomeClassifier(device=device, n_jobs=num_cpus, **hps).fit(self.preprocess(X, y=y), y)
```

The declaration, field by field:

- `loader`: `"package.module:Class.method"` for a method the estimator's `fit` calls (the estimator
  is its first argument), or `"package.module:function"`, also `"package.module:Class.classmethod"`,
  for a call that returns the network. A tuple when the library has one class per task. Name the
  attribute the library's code looks up at call time: a class for a method or classmethod, the
  module that binds the function for a function (`from x import f` binds `f` in the caller's module,
  so declare `"caller.module:f"`, not `"x:f"`; LimiX declares both modules that bind it).
- `key`: the loader's inputs that decide which network is built, as estimator attribute names for a
  method or argument names for a function. Inputs that only change how the network is used (an
  ensemble size, a seed) stay out. The device is part of the key by itself: the loader's `device`
  input (`device_param` renames it), else `self.device` when `_fit` sets it before the loader runs
  (Causilo, LimiX and Nori do, since their loaders name no device), else the fit's `num_gpus`.
- `disabled_by`: input names (disable when truthy) or predicates over the inputs, for
  configurations under which the library writes into or casts the network (a compiled module, a
  cached training context, a forced dtype); that fit builds its own.
- `copy_per_fit`: `True` for a fine-tuning model (Mitra-v2, TabSTAR-v1.1): the registry keeps the pristine
  network and every fit, the one that built the entry included, trains a deep copy and pickles it.

Everything else is `AbstractTorchModel`'s: the first call in the process runs the library's code and
registers what it produced (the return value, and for a method the attributes it set on the
estimator; lists and dicts are copied per estimator, modules and tensors shared), every later call
with the same inputs and device reuses it, a network the library built on the CPU is moved to the
key's device once (as the library's `fit` would), the fitted model pickles without the network and
takes it back on load (or rebuilds it through the loader in another process), `set_device` swaps
registry entries instead of moving a shared module, `prepare_for_inference` attaches and `eval()`s,
and `get_info()["shared_weights"]` records the key, the device, `loaded_by` and
`present_before_fit`. Sharing is off for a fit with `ag_args_fit={"share_pretrained_weights": False}`,
per class through `model_class_settings={"<ag_key>": {"share_weights": False}}` (a base with several
registered versions sets `class_settings_per_subclass = True` so each owns its switch), and for a
configuration named in `disabled_by`. `fold_fitting_strategy` and `refit_folds` stay the wrapper's
ordinary ensemble arguments: sharing pays off with `sequential_local` and is harmless otherwise.

**The library contract, and adapters.** A library is shareable when it has one loader call whose
inputs are estimator parameters and whose effect is to produce the network. Check that before
integrating, and when the library loads inside `__init__` ask its maintainers for a separable
loader (a `_load_model` its `fit` calls) or a `network=` constructor argument first. Only then
write an adapter in `<model>/_estimators.py`: a `load_network(...)` function replicating the loading
half of the constructor (declared as the loader; its parameters are the key) and, when the
constructor cannot take a prebuilt network, a constructor replica around it. The module docstring
opens with "Developer fix", names what the library should offer instead, links the upstream ask, and
the replica is guarded against library bumps (a signature check, or a re-diff note against the
pinned commit). In-tree: `exaone_tabular/_estimators.py` (loader only; the constructor accepts
`model=`). TabDPT had a loader plus a constructor replica until its maintainers merged the separable
`_load_model` (layer6ai-labs/TabDPT-inference#79); `tabdpt/model.py` now declares it like TabICL and
the extra requires the first release that ships it (1.3.1). Its constructor calls the loader before it
resolves `compile`, so that flag cannot go in `disabled_by`: the wrapper overrides `_shares_weights`
to keep a compiling fit on its own network. Nori's predictor loads lazily at the first predict, so
`_fit` builds it eagerly (one private call, noted as a library ask). Wrappers that do not care about
sharing declare nothing. "Developer fixes" below is the general form of this pattern.

References: `tabicl/model.py` (the example above), `tabpfn_3/model.py` (a predicate in
`disabled_by`; TabPFN-2.5 keeps its own copy in `tabpfnv2_5/model.py`), `causilo/model.py` and
`limix/model.py` (function loaders without a device input), `tabfm/model.py` (a module function with
`dtype` in the key), `mitra_v2/model.py` and `tabstar_v1p1/model.py` (`copy_per_fit`).

Tests: `tests/tabarena/models/test_shared_weights_models.py` discovers every registered class that
declares `shared_weights` and checks the declaration: well-formed, the loader resolves when the
library is installed, the keyed inputs are the loader's parameters, the named disablers switch
sharing off, the class settings carry `share_weights`. Nothing to add per wrapper.
`pytest -m models tests/tabarena/models/test_shared_weights_models.py -k <Model>` fits the real
library twice and asserts one network, a weightless pickle that reloads and predicts the same, and
equal predictions with sharing switched off (a fine-tuning model: its own copy in the pickle).


## Developer fixes: when the library gets in the way of the warm-up

The warm-up and the shared weights assume a library that imports without side effects, builds its
network in one separable call and leaves process-global state alone. When a library does not, the
wrapper carries the smallest workaround that restores those assumptions, and the workaround is
marked so it can be found, reviewed and removed. Switching the warm-up off for the model
(`warmup_modules = ()`, `warmup_dummy_fit = False`) is not the answer: it moves the library's cost
back into the timed fit for that one model, which is what the warm-up exists to prevent.

The header is the contract. The module docstring, function docstring or comment opens with
`Developer fix` (inline: `# Developer fix: ...`) and then states, in this order:

1. what the library does (the import-time flag, the lazy load, the constructor load, the leaked
   handler) and the version this was written against;
2. what the wrapper does about it, in one sentence;
3. what the library should offer instead, and the upstream issue or PR once filed.

```python
"""TabDPT's network load as a separable call, and a constructor that takes the network.

Developer fix. ``tabdpt.estimator.TabDPTEstimator.__init__`` (tabdpt 1.2.0) reads the checkpoint and
builds the network inside the constructor and offers neither a constructor argument nor a reload
hook for an existing network. ... The library could offer both itself, as a ``network=`` constructor
argument or a ``_load_model`` method its ``fit`` calls; that is proposed upstream in
https://github.com/layer6ai-labs/TabDPT-inference/pull/79 ...
"""
```

Shapes seen so far, each with its in-tree reference:

| The library... | The fix | Reference |
|---|---|---|
| sets a global torch flag when imported (TF32, float32 matmul precision), or cuDNN flags, RNG environment variables or the root logger when it fits | a context manager that imports the library, pins the flag right after the import (so every fit computes the same way whichever code imported the library first) and restores the caller's state on exit; fit, predict and the warm-up's import all run inside it | none in tree at the moment (iLTM had one until iltm 0.1.7 scoped TF32 to its own fit and predict behind `allow_tf32`) |
| builds its network at the first predict, not in `fit` | call the build at the end of `_fit` (the load is then shared and the timed predict starts warm) | `nori/model.py`: `self.model._get_predictor()` |
| loads the checkpoint inside `__init__` | `load_network(...)` in `<model>/_estimators.py`, the loading half of the constructor, declared as the `shared_weights` loader; a constructor replica when the constructor cannot take a prebuilt network, guarded by a signature check | `exaone_tabular/_estimators.py` |
| a bug on the fit or predict path (a module-level `logger` that only `__init__` defines, so an unpickled child crashes) | the narrowest idempotent patch, applied where the code path enters the library | none in tree at the moment |

Before writing one: ask the maintainers for the seam (an import without side effects, a
`_load_model` the estimator's `fit` calls, a `network=` argument, an eager build), file the issue or
PR, and link it from the header. `grep -rn "Developer fix" packages/tabarena/src/tabarena/models`
lists the outstanding ones; remove each when a release ships the fix and bump the pin in
`pyproject.toml` together with it. A global-state fix keeps working with the warm-up because it
pins one explicit value, which holds whether the warm-up's dummy fit or the first fold imported the
library.


## Foundation-model weights: always pin the HF checkpoint revision

Any foundation model whose weights come from Hugging Face must pin `revision=` to a specific
commit on every `hf_hub_download` / `snapshot_download` call the wrapper or its `prefetch_weights`
makes, and hand the pinned file to the library where it takes a path; never resolve against the
repo's current default branch. Without it, a push to the HF repo silently changes the weights every subsequent fit uses,
with nothing in this repo recording that it happened (see autogluon/tabarena#510 for the incident
that prompted this).

```python
#: Commit pinned so the checkpoint fetched here never silently changes if the repo's default
#: branch moves. Bump deliberately (with a note on what changed) when picking up a newer checkpoint.
_HF_REVISION = "<commit-sha-from-huggingface.co/api/models/{repo}>"

@classmethod
def prefetch_weights(cls) -> str:
    """Download the pinned checkpoint into the Hub cache and return its local path (head-node prefetch)."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id="SomeOrg/SomeModel", filename="checkpoint.safetensors", revision=_HF_REVISION)
```

Resolve the commit from `https://huggingface.co/api/models/{repo_id}` (the `sha` field) at the time
you write the wrapper, not by hand-guessing. Wire the function or classmethod into
`ModelInfo(prefetch_weights=...)` so the `benchmark-model` skill's head-node prefetch fills the cache
before the jobs run; a wrapper that needs assets beyond its checkpoint (a tokenizer, a config
repository) fetches them there too, with the same pinned `revision=`. A library that resolves its
own checkpoint by name (tabpfn, tabdpt) is prefetched through its own download function.

---

## Categorical & missing-value handling — prefer the library's native path

A frequent review finding: wrappers needlessly label-encode categoricals, impute with `fillna(0)`,
and cast to a NumPy object array — all of which **destroy signal** when the library has native
categorical/missing handling (CatBoost-style models, EBM, RealMLP, etc.).

Decision order:

1. **Does the library accept a DataFrame and handle categoricals/NaN natively?** Then pass the
   frame through unchanged. Read the categorical columns from the dtypes (AutoGluon keeps them as
   `category` when `valid_raw_types` allows) and pass their names — don't re-encode:
   ```python
   def _preprocess(self, X, is_train=False, **kwargs):
       X = super()._preprocess(X, **kwargs)
       if is_train:
           self._cat_col_names = list(X.select_dtypes(include="category").columns)
       return X
   # in _fit: model.fit(X, y, cat_features=self._cat_col_names or None, ...)
   ```
   Let the library route NaN to its own missing bin — **do not** `fillna(0)` (0 collides with a real
   value and is not "missing").
2. **Only if the library needs purely numeric input** should you label-encode (e.g. via
   `LabelEncoderFeatureGenerator`) and impute — and then impute deliberately, not blindly with 0.

---

## Memory estimation — implement it for CPU models that fan out across folds

Shipping without an estimate is fine (leave `_estimate_memory_usage_static` unimplemented and add
a `# TODO`), but for CPU models a real estimate is what lets the scheduler safely fit
cross-validation folds in parallel — a big usability win that reviewers will ask for. When you can
estimate peak memory from `(n_rows, n_features, n_classes, …)`, implement the classmethod
`_estimate_memory_usage_static`. That single method is the whole opt-in: AutoGluon 1.6 derives
`can_estimate_memory_usage_static` from its presence and the base `_estimate_memory_usage` already
forwards to it, so there is no tag to flip and no instance wrapper to write. Reference:
`autogluon/tabular/src/autogluon/tabular/models/ebm/ebm_model.py` (`_estimate_memory_usage_static`).

GPU models have a parallel hook, `_estimate_gpu_memory_usage_static`, which enables VRAM safety
checks the same way. Without it AutoGluon budgets parallel folds against node RAM, which is why
benchmark runs pass `fake_memory_for_estimates` (see the `benchmark-model` skill).

---

## hpo.py template

Default: empty search space (fine for foundation models with a single checkpoint). Add hyperparameters only when explicitly requested.

```python
from __future__ import annotations

from tabarena.models.{ModelKey}.model import {ClassName}Model
from tabarena.utils.config_utils import ConfigGenerator

gen_{ModelKey} = ConfigGenerator(
    model_cls={ClassName}Model,
    search_space={},
    manual_configs=[{}],
)

if __name__ == "__main__":
    from tabarena.legacy.benchmark.experiment import YamlExperimentSerializer

    print(
        YamlExperimentSerializer.to_yaml_str(
            experiments=gen_{ModelKey}.generate_all_bag_experiments(num_random_configs=0),
        ),
    )
```

### With hyperparameter search space (optional)

```python
from autogluon.common.space import Categorical, Real, Int

search_space = {
    "learning_rate": Real(1e-4, 1e-2, log=True),
    "n_layers": Int(2, 6),
    "dropout": Categorical(0.0, 0.1, 0.2, 0.3),
}

gen_{ModelKey} = ConfigGenerator(
    model_cls={ClassName}Model,
    search_space=search_space,
    manual_configs=[{}],
)
```

### Iterative / boosting models (n_estimators)

For gradient-boosting-style models with early stopping (and a provided val set — see the `_fit`
contract above):

- Set a **high** `n_estimators` cap in `_set_default_params()` — other boosting models use ~10000,
  not a few hundred. Early stopping picks the real count; the cap is just headroom.
- **Don't also put `n_estimators` in the HPO search space** once it's a fixed high cap in the
  defaults. Searching a budget that early stopping already controls only adds noise and duplicates a
  value that's pinned elsewhere.

---

## info.py template

Defines the per-model `MethodMetadata` + `ModelInfo`. `info.py` is the file `discover_models()` walks — populating it is what makes the model visible to the registry.

```python
from __future__ import annotations

from tabarena.models._method_metadata import MethodMetadata
from tabarena.models._model_info import ModelInfo
from tabarena.models.{ModelKey}.hpo import gen_{ModelKey}
from tabarena.models.{ModelKey}.model import {ClassName}Model


{ModelKey}_method_metadata = MethodMetadata.config(
    method="{ModelName}",                  # e.g. "TabSTAR"
    display_name="{ModelName}",
    compute="gpu",                          # or "cpu"
    date="YYYY-MM-DD",                     # date of the benchmarking run (or planning date if unbenchmarked)
    ag_key="{ag_key}",                     # MUST equal {ClassName}Model.ag_key EXACTLY, incl. any "TA-" prefix (e.g. "TA-DENSELIGHT")
    model_key="{MODEL_KEY_UPPER}",         # short upper-case key (e.g. "DENSELIGHT"), commonly ag_key without the "TA-" prefix. This value is the model's config_type — add it to get_model_family() (SKILL Step 4d) or the leaderboard shows ❓ Other
    config_default="{ModelName}_c1_default_BAG_L1",  # HPO models only, see "Config naming" below; omit it for a single-config model
    can_hpo=True,
    is_bag=True,
    has_raw=True,
    has_processed=True,
    has_results=True,
    suite="tabarena-YYYY-MM-DD",
    # Storage backend is inferred from the cache location in cache_kwargs: once results are hosted
    # in the official pool, set cache_kwargs={"bucket": ..., "prefix": ...} and cache_type infers
    # "r2" (the default public backend). Omit cache_kwargs until hosted -> cache_type infers
    # "local". (s3/r2 require bucket+prefix in cache_kwargs; "local" forbids them — construction
    # raises on a mismatch.)
    cache_kwargs={"bucket": "tabarena", "prefix": "cache"},
    verified=False,                         # flip to True once benchmark run is signed off
    reference_url="{doc_url}",
    # Who develops the model, as the leaderboard names it next to its logo; spell an existing
    # organization exactly as other info.py files do. Leave unset for a solo author's package.
    organization="{Organization}",
    # The license that governs *using* the model: the pretrained weights for a foundation model
    # (check the Hugging Face model card, not just the repo), else the library. SPDX id where one
    # exists. `commercial_use=False` for research-only / non-commercial weights; the leaderboard's
    # "Include non-commercial methods" toggle and its $ marker read it.
    license="Apache-2.0",
    commercial_use=True,
)


{ModelKey}_info = ModelInfo(
    model_cls={ClassName}Model,
    search_space=gen_{ModelKey},
    method_metadata={ModelKey}_method_metadata,
    pip_extra=("{pip_package}",),
)
```

`pip_extra` is the tuple of pip specs the auto-discovery uses when computing what extras to install for this model — list every dependency the wrapper imports lazily.

**Config naming (`config_default`):** the name is decided by the run, not by the model, so it can only
be confirmed once raw results exist. The experiment bundle appends the preprocessing pipeline name to every
config id (`_build_experiments_for_pipeline` in `benchmark/experiment/bundle.py`): the TabArena-v0.1 bundle
runs the AutoGluon `default` pipeline, so its first curated config is `{ModelName}_c1_default_BAG_L1`, for
HPO and default-only models alike (CTBoost and ChimeraBoost have it with `can_hpo=True`, Causilo and
Mitra-v2 with `can_hpo=False`). The BeyondArena bundle's `tabarena_default` pipeline adds no suffix, giving
`{ModelName}_c1_BAG_L1`, which is also the shape of every TabArena suite processed before June 2026. The
prefix is the `method` name, not the raw `ag_name` (`TA-...`), because processing renames configs to the
method. Before uploading, `python scripts/run_process_method.py <run>/data --method-metadata ...` prints the
post-rename value in its comparison table; a `config_default` row marked `NO` fails processing, so fix it
to the inferred value (the `upload-method` skill does this). A single-config model (`can_hpo=False`, the
usual case for a foundation model) needs no `config_default` at all: its lone config is the default, the
comparison table marks the field `not declared`, and processing records the resolved name in the cached
`metadata.yaml`. Declare it only for HPO models.

**Storage conventions:**
- Use `MethodMetadata.config(...)` (the config-method constructor — it sets `method_type="config"` and exposes the config-only fields `ag_key` / `model_key` / `config_default` / `name_suffix` / `can_hpo` / `is_bag`). Baseline/portfolio methods use `MethodMetadata.baseline(...)` / `MethodMetadata.portfolio(...)`.
- **Don't set `cache_type` by hand** — it's inferred: `"r2"` when `cache_kwargs` carries a remote location (`{"bucket": ..., "prefix": ...}`), else `"local"`. Set it explicitly only to force `"s3"`.
- **All cache config lives in `cache_kwargs`** (a dict), not top-level fields — so a casual (local) model isn't shown remote-storage knobs and future backends can add their own keys. The remote location is `cache_kwargs={"bucket": ..., "prefix": ...}`; for s3 add `"upload_as_public": True` for a public-read ACL. A local (unhosted) model sets no `cache_kwargs`. (`upload_as_public`, `s3_bucket`/`s3_prefix`, and `bucket`/`prefix` are no longer top-level args.)
- For artifacts hosted in the **legacy public-S3 pool**, prefer the `MethodMetadata.tabarena_legacy_s3(...)` preset, which fixes `cache_type="s3"` and the public-read ACL (`cache_kwargs={"upload_as_public": True}`) for you.

---

## __init__.py template

```python
from __future__ import annotations

from tabarena.models.{ModelKey}.hpo import gen_{ModelKey}
from tabarena.models.{ModelKey}.info import {ModelKey}_info, {ModelKey}_method_metadata

__all__ = ["gen_{ModelKey}", "{ModelKey}_info", "{ModelKey}_method_metadata"]
```

---

## Test config (no per-model test file in `tests/`)

Models are fit-tested by the single registry-driven `tests/tabarena/models/test_all_models.py`,
which parametrizes over `get_model_registry()` and calls `FitHelper.verify_model(...)` per model.
A new model is picked up automatically once its `info.py` is discoverable — **do not write a
`test_{ModelKey}.py` under `tests/`**. Tests specific to the wrapper go into the model's own
`models/{ModelKey}/tests/` instead, outside the default suite and CI (SKILL.md, Step 3f).

Only add a speed-up override to `tests/tabarena/models/smoke_configs.py` if the default
(empty hyperparameters, all problem types) is too slow or unsupported. Key by the model's
`MethodMetadata.method` (the registry key):

```python
# tests/tabarena/models/smoke_configs.py -> SMOKE_OVERRIDES
SMOKE_OVERRIDES: dict[str, ModelSmokeTest] = {
    ...
    "{ModelName}": ModelSmokeTest({"max_epochs": 1}),          # faster toy fit
    # or, for a regression-only model:
    # "{ModelName}": ModelSmokeTest(problem_types=("regression",)),
}
```

GPU-only models (`MethodMetadata.compute == "gpu"`) are skipped automatically when no CUDA
device is available, and any model is skipped when its optional dependency isn't installed.

---

## Registry update snippets

### `packages/tabarena/src/tabarena/models/__init__.py` — lazy class entry

```python
# Add to _LAZY_CLASSES (keep alphabetised by class name):
_LAZY_CLASSES = {
    ...
    "{ClassName}Model": "tabarena.models.{ModelKey}.model",
    ...
}

# `__all__` is auto-derived from `_LAZY_CLASSES` + `_EAGER_EXPORTS` — do NOT edit it by hand.

# Add to the TYPE_CHECKING block (keep sorted):
if TYPE_CHECKING:
    ...
    from tabarena.models.{ModelKey}.model import {ClassName}Model
```

`utils.py` needs no edit: `get_configs_generator_from_name()` resolves the search space from the
auto-discovered `MODEL_REGISTRY`, so there is no `name_to_import_map` to update.

### `packages/tabarena/pyproject.toml`

```toml
# In [project.optional-dependencies]:
{ModelKey} = ["{pip_package}"]

# In the extended extra (append "tabarena[{ModelKey}]" — keep the list sorted):
extended = [
  ...
  "tabarena[{ModelKey}]",
]
```

---

## Multi-file models (optional)

If the wrapper needs supporting modules, organise them under a private subfolder of `packages/tabarena/src/tabarena/models/{ModelKey}/`:

```
tabarena/models/modernnca/        # example of a multi-file model
  __init__.py
  hpo.py
  info.py
  model.py
  _internal/
    __init__.py
    base.py
    data.py
    modernnca_method.py
    num_embeddings.py
    ...

tabarena/models/limix/             # example with vendored upstream code
  __init__.py
  hpo.py
  info.py
  model.py
  _vendor/
    __init__.py
    LICENSE.txt
    inference/
    model/
    utils/
```

Conventions:
- **`_internal/`** is the default for hand-written helpers (preprocessors, adapters, glue).
- **`_vendor/`** is reserved for code copied verbatim from an upstream project — keep the original layout and ship the license file.
- Both subfolders are private to the model; everything imports through absolute paths like `tabarena.models.{ModelKey}._internal.<submodule>`.
- A single model folder may legitimately contain **both** `_internal/` and `_vendor/` if it has hand-written wrapper helpers around a vendored library.

---

## Metadata artifacts

`info.py` is now the single source of truth for `MethodMetadata`. There's no separate "add a metadata entry" step when first introducing a model.

If/when the model has been benchmarked and its results processed + uploaded, also import the metadata you defined in `info.py` into the arena collection in `packages/tabarena/src/tabarena/contexts/tabarena/methods.py` (add it to `tabarena_method_metadata_collection.method_metadata_lst`; see the `upload-method` skill). That step is for downstream artifact handling only — it is not required for the model to work in the registry.

---

## Common patterns from existing models

### Handling missing validation split
```python
if X_val is None:
    from autogluon.core.utils import generate_train_test_split
    X, X_val, y, y_val = generate_train_test_split(
        X=X, y=y, problem_type=self.problem_type, test_size=0.33, random_state=0,
    )
```

### Inverse label transform (needed if passing original labels to external model)
```python
if self.problem_type in ["binary", "multiclass"]:
    y = self.label_cleaner.inverse_transform(y)
    if y_val is not None:
        y_val = self.label_cleaner.inverse_transform(y_val)
```

### fixed_random_state (for models where random state affects preprocessing)
```python
fixed_random_state: int = 0
# In _fit():
if self.fixed_random_state is not None:
    hps[self.seed_name] = self.fixed_random_state
```

### max_rows / max_features limits
```python
_default_auxiliary_params_extra = {
    "max_rows": 100_000,
    "max_features": 2000,
}
```
AutoGluon 1.6 also offers `min_features` / `min_cells` / `max_cells`, and reports a constraint
miss as a skip rather than a failure. Keys are validated, so a typo fails `verify_model`
instead of being silently ignored.

A declared limit skips every task above it, and certify does not test it. Declare one only for a
fit that failed without it, and write the failing task and its error next to the limit (the
benchmark-model skill's failure table). A limit taken over from the authors' docs alone is left out.
