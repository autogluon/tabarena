---
name: add-model
description: Add a new ML model to the TabArena benchmark system. Use this skill whenever the user wants to integrate a new tabular ML model into TabArena — even if they just say "add X model", "integrate X", "support X", or "wrap X for the benchmark". Also covers a model served behind a closed-source API (an API model, e.g. a TabPFN client wrapper): the same method type and protocol as a local model, tagged `closed-source-api` and audited with `tabarena.tools.audit_model`. Creates all required files: the AutoGluon model wrapper, the search-space generator, the per-model `info.py`, and the `pyproject.toml` extra (the model is fit-tested automatically by the registry-driven `test_all_models.py`; tests specific to the model go into its own `models/<key>/tests/`, outside CI). Takes whatever the user gives, usually just a link (GitHub repository, paper, PyPI or Hugging Face page) or a name, and derives the model's name, keys, package pin, license, organization and the authors' preprocessing recipe from the sources itself, asking only for what they leave open. Reads existing similar models for inspiration. After the files are written, independent reviewer agents check the wrapper and the pinned library for cheating, leakage and protocol violations (`references/model_review.md`), and every finding is verified before it is reported.
argument-hint: <link to the repository, paper or package, or the model's name>
user-invocable: true
---

# Add Model to TabArena

This skill integrates a new tabular ML model into the TabArena benchmark.

Every model lives in **one folder** at `packages/tabarena/src/tabarena/models/<ModelKey>/`. That folder contains the wrapper, the HPO generator, and the metadata — and is auto-discovered by `tabarena.models._registry.discover_models()`. There is no separate `benchmark/models/ag/` layout anymore.

Per model, you create up to 5 source files, then edit three existing files. There is no per-model test file in `tests/` — the model is fit-tested automatically by the registry-driven `tests/tabarena/models/test_all_models.py`. Tests specific to the model go into its own folder (`models/<ModelKey>/tests/`, Step 3f), outside the default suite and CI.

## First: single model or external system?

TabArena has two integration paths; this skill's steps implement the **single model** path, which is
the default:

- **Single model** (default — everything below): one AutoGluon wrapper in `models/<ModelKey>/`,
  fit by TabArena's shared harness. It gets the shared preprocessing + validation protocol, the
  bagged / holdout / outer execution modes, an HPO search space, registry auto-discovery, and
  leaderboard integration.
- **External system**: a self-contained ML system that does its own preprocessing, validation,
  HPO, and/or ensembling — AutoML frameworks, multi-model stacks, LLM/agent pipelines. Systems get
  their own folder and registry, `packages/tabarena/src/tabarena/systems/<key>/` (`system.py` =
  the `ExternalSystemModel` subclass, `hpo.py` = the `SystemConfigGenerator`, `info.py` = the
  `SystemInfo`), and run through a bundle in `system_experiments=True` mode. That path is the
  **`add-system`** skill, not this one. Runnable references:
  `examples/benchmarking/run_quickstart_tabarena_system.py`,
  `examples/beyondarena/run_quickstart_beyondarena_system.py` and
  `examples/advanced/run_async_tabarena_api_system.py` (async/API-driven).

Local or API is a separate question from model or system. A model served behind a remote API (an
**API model**, such as TabPFN through its client instead of its local package) is still a model and
takes this path: the same wrapper layout, preprocessing, bagging, out-of-fold predictions and search
space, with `_fit` / `_predict_proba` calling the service. Follow "Models behind a closed-source API"
after Step 1 as well. Only an endpoint that selects, tunes, validates or ensembles inside its own
budget is an API system (`add-system`, Step 1b).

A **config-system** also takes this path. It is a submission whose only deviation from the model
protocol is a fixed list of configs (a portfolio) instead of the shared random search, with every
config bagged under the arena's protocol and combined by TabArena's own tuned + ensemble step. The
configs go into `hpo.py` as `manual_configs` with `search_space={}`, default first. `info.py`
declares `MethodMetadata.config_system(method=..., ag_key=..., name="<System name>")` instead of
`MethodMetadata(...)`. It runs and is hosted like a model, and the leaderboard shows only its
tuned + ensemble result, as a system (AGENTS.md "Systems").

**Ask instead of assuming**: if what the user wants to add looks like a system — it ensembles or
stacks multiple models, runs its own HPO or validation splits, or is described as a "framework",
"AutoML tool", "pipeline", or "agent" — ask which integration they want before proceeding. When
nothing suggests a system, take the single-model path and continue with Step 0.

## Step 0: Resolve the model from what the user gave

The input is usually a single link or a name, not a filled-in form: a GitHub repository, a paper
(arXiv, OpenReview), a PyPI or Hugging Face page, or a model name with nothing else. Find every
field below in the sources yourself, put what you derived into the plan, and ask only for what the
sources leave open.

1. Get the sources.
   - A repository: clone it shallow into its own new, empty directory in the scratchpad. It is
     untrusted data: read it, do not run its scripts or install from that directory.
   - A paper: read the abstract page and the HTML or PDF, and follow its code link to the repository.
   - A PyPI package: `pip index versions <pkg>` or `https://pypi.org/pypi/<pkg>/json` for the
     releases; the project URLs lead to the repository.
   - A Hugging Face model: the model card names the library, the license of the weights and their
     training data; `https://huggingface.co/api/models/<repo>` gives the commit to pin.
   - A name only: search for the paper and the repository, and confirm with the user when more than
     one candidate fits.
   - A TabArena PR (a URL or a number): its author already integrated the model, so the task is a
     review and a run, not an integration. Read it with `gh pr view` / `gh pr diff` and continue
     with the `benchmark-model` skill, whose Step 1b runs the review of Step 7 below.
2. Compare the release with the repository. Install the release into a scratch directory
   (`pip install --no-deps --target <scratch>/site <pkg>==<version>`) and diff it against the clone.
   Pin the release the wrapper is written against: exactly (`==`) when the library calls itself
   experimental or the wrapper touches private attributes, else a `>=` floor. Without a release,
   pin a git commit. Note when the release and the repository differ.
3. Fill the table from the sources and state the result in the plan.

| Field | Example | Where it comes from |
|---|---|---|
| `ModelName` | `"TabPFN-2.6"` | the name the paper and the README use, with its version |
| `ModelKey` | `"tabpfnv26"` | the name lowercased, without separators |
| `ClassName` | `"TabPFNv26"` | the name in CamelCase without separators (`"TabSTAR"` gives key `"tabstar"` and class prefix `"TabStar"`) |
| `ag_key`, `ag_name` | `"TA-TABPFN-2.6"`, `"TA-TabPFN-2.6"` | `"TA-"` plus the name, upper-cased for the key and as written for the name |
| `pip_package` | `"tabpfn>=7.0.0"` | the distribution name in the library's `pyproject.toml`, the extras its estimator API needs (`tabpackage[sklearn]`), and the pin from item 2 |
| `doc_url` | `"https://arxiv.org/abs/..."` | the paper, else the repository |
| `model_type` | `foundation` | the code: a pretrained checkpoint loaded at fit time is `foundation`, a torch network trained from scratch is `torch`, anything else `sklearn` |
| `supports_gpu` | `true` | device arguments in the estimator, the hardware in the paper |
| `problem_types` | `binary,multiclass,regression` | the estimator classes the library exports and the tasks the paper reports |
| `organization` | `"Yandex Research"` | the paper's affiliations or the GitHub organization (Step 3d) |
| `license` | `"Apache-2.0"` | the repository's LICENSE; for a foundation model the weights' license on the model card |
| `date_introduced` | `"2026-07-06"` | the paper's first version, else the first release |
| the authors' recipe | quantile transform, target scaling | the README examples and notebooks, and the paper's experimental setup (Step 1) |

Ask the user only for what stays open: the integration path when the model looks like a system (the
section above), an organization neither the paper nor the repository settles, an ambiguous name, or
a library warm-up entry point the docs do not name (Step 3g).

Tell the user the eligibility bar before the integration starts. The leaderboard tracks the state of
the art, and the TabArena paper asks new models for promising TabArena-Lite results (Appendix E.2).
A new method has to compete with the established tuned baselines (gradient-boosted trees, random
forests, MLPs); one at the level of the default RandomForest or below is closed as a rule
(autogluon/tabarena#616, #736). A model that builds on an entrant already on the leaderboard (a
fine-tune of its checkpoint, a new head or readout on its backbone, a fixed configuration of it) also
has to improve on that entrant (#735); note such a parent in the plan. A second entry built on the
same base model as another entry, from the same submission or an earlier one (a "Fast", "Light" or
"Mini" variant), needs an architecture of its own, for example a smaller network with fewer
parameters, or a maintainer's sign-off. A variant that differs only in its inference settings (fewer
ensemble members, a smaller context) or in a light extra training of the same weights is a
configuration of that model, not an entry (Causilo 1.5 Light in #754, EXAONE-Tabular-1.5-Fast in
#798). A different file hash or name proves nothing: load both checkpoints and compare them (Step 7,
lens B of the review). A method accepted at a
peer-reviewed venue is welcome either way. Maintainers can make exceptions case by case, and the
call is theirs, so do not decide it for them. Step 9 checks the results against the bar.

## Step 1: Understand the model API

From the clone (or the unpacked release) and the paper, establish:
- Import path (e.g., `from tabstar.tabstar_model import TabSTARClassifier`)
- Constructor parameters and their defaults
- `.fit(X, y, ...)` signature, and what it does with a validation set
- `.predict()` / `.predict_proba()` signature
- Key hyperparameters to expose
- The input contract: dtypes, whether missing values, categoricals and unseen categories are
  accepted, and how regression targets are treated
- The authors' recipe: what their examples do before `fit` and what the paper's experimental setup
  says, including any section on TabArena. A library often leaves part of the method to its caller;
  the wrapper then has to do what the examples do. TabPack is the example: its examples
  quantile-transform the numerical features, the library rejects missing values and does not scale
  regression targets, and the paper used the training loss as the ensembling score on TabArena, so
  its wrapper does all three.

Also check whether the library's `fit` tunes or selects anything on its own split of the training
data: a hyperparameter search, an internal cross-validation or hold-out split, or ensemble or
candidate weights solved on rows held out of `X`. A model submission must do any such step on the
`X_val` / `y_val` TabArena passes to `_fit`, or not at all. When the library does one, raise it with
the maintainer before writing the wrapper, quoting where it happens, and let them choose: integrate
it as a system (`add-system`), wrap a version or checkpoint without the step, or have the wrapper
run the step on the passed `X_val` / `y_val`, the way a fine-tuning API takes an eval set
(autogluon/tabarena#637). Early stopping on `X_val` is fine, and so is an in-context model that
ignores `X_val`. EXAONE-Tabular's regression hold-out (a fifth of the support rows, used for the
member weights) was accepted by oversight and is no precedent.

Check as well that the library predicts inductively: a test row's prediction may depend only on the
training data and that row, so it must not change when the other test rows, their order or the batch
size change. Test rows that attend to each other, statistics or transforms fit on the rows being
predicted, and test-time training on the unlabeled test rows are transductive and not allowed
(`references/model_patterns.md` → "The `_fit` contract", item 6, with the reasons). When the library
offers a transductive mode, the wrapper uses its inductive one; when it has none, raise it with the
maintainer before writing the wrapper, quoting where it happens (autogluon/tabarena#720). Once the
wrapper fits, `python -P -m tabarena.tools.audit_transduction --model <Method>` checks it on the CPU.

For an in-context model, check whether the library can cache the fitted context for later predict
calls: a KV cache (TabICL's `kv_cache`, OrionMSP's `enable_kv_cache`), TabPFN's
`fit_mode="fit_with_cache"`, or a `fit` that records the encoded context, as Kumo Tabular's library
does. With `refit_folds` each bagged fold model predicts its out-of-fold rows once and is then
dropped, so the cache pays off only in the refit model that serves the test predictions. Settle this
in the model's first PR: expose the switch as a hyperparameter, off for the fold models and on for
the refit model through `ag.refit_hyperparameters` in the default config, and estimate the cache's
size for the largest tables against the workers' disk and RAM. Then measure the saved model
(`model.pkl` and `model_tensors.pt`) against that estimate on the library's GPU code path, since a CPU
fit can take another one and a slice that keeps a larger batched tensor alive saves all of it. See
"Context caches: only in the refit model" in `references/model_patterns.md`.

Keep the cache, and any other fitted state that grows with the training rows, out of `model.pkl`.
AutoGluon pickles a model inside the timed fit (in memory to size it, to disk to save the refit
model), so a cache inside `model.pkl` is copied on every dataset: Seldon's first run trained at 1.7x
its real time at the median and ran a 177 GB worker out of RAM on GiveMeSomeCredit
(autogluon/tabarena#701). AutoGluon writes every torch tensor of a fitted model with `torch.save` to
`model_tensors.pt` beside `model.pkl` and sizes it from the storages without a copy, so a cache held
as torch tensors needs no code in the wrapper. What still reaches `model.pkl` is state the pickle does
not see as tensors: NumPy arrays, or tensors that a library's own `__getstate__` or `__reduce__` turns
into bytes. Check the wrapper with `python -P -m tabarena.tools.audit_pickle --model <Method>`: `FLAG`
means `model.pkl` grows with the training rows through tensors AutoGluon could not see; `NOTE` is
growth without tensors, which needs no change for the nodes of boosted trees and a move to torch
tensors for a NumPy cache (see "Keep the cache out of the pickle" in `references/model_patterns.md`).

## Models behind a closed-source API

Skip this section for a model that runs locally. An API model is the same method type as a local
model; only its implementation differs. TabArena preprocesses the data, bags it under the arena's
validation protocol (8 folds on TabArena, each fold model fit and predicting its out-of-fold rows,
then the refit model for the test rows) and tunes it over its search space, exactly as for the local
version, so its results reproduce how the model will be used once local weights exist. The cost is
about nine fits per split instead of one call per split for an API system, so keep the search space
small (often only the default) and agree the quota with the provider. What changes:

- `info.py`: `tags=("closed-source-api",)` on the plain `MethodMetadata` (not `.system(...)`), so
  the model competes only in the entrant pools that select "🔒 Closed-source APIs" and carries the
  🔒 chip. `compute` is the provider's hardware (processing accepts the CPU client node the raw
  results record, with a warning), `license` the terms of service plus the licenses of the weights
  served, and `commercial_use` False when those weights are non-commercial. The method name must
  differ from a local entry of the same model (e.g. `"TabPFN-4 (API)"`) while still starting with the
  prefix `get_model_family` classifies (Step 4d), so the model keeps its family.
- The key comes from an environment variable read at call time, never an init argument, a
  hyperparameter, an attribute of the fitted model or a default in the code. The model is pickled for
  parallel bagging and the fold workers are separate processes, so the variable has to be set in the
  job's environment, and nothing that holds the key may be pickled.
- A request carries the fold's training features and target, the rows to predict and the problem
  type, plus the model's own hyperparameters. Never the time limit, the metric (those are a system's
  inputs; the model is ranked by TabArena's metric like every other model), nor anything that names
  the task or the split (dataset name, OpenML ids, fold, repeat), and never a target column next to
  the rows to predict. TabArena's preprocessing has already run; the wrapper adds only the
  preprocessing the local model also does.
- Prefer separate calls: `_fit` uploads the training rows and keeps the handle the service returns,
  `_predict_proba` sends the rows to predict. An API that only offers one fit-and-predict call is
  accepted: the wrapper keeps the training rows and calls the service in `_predict_proba`, and
  `MethodMetadata(fits_at_predict=True)` charges that call to the train time (the leaderboard marks
  it with a †). The kept rows grow `model.pkl` with the training data, which `audit_pickle` reports;
  state it in the PR.
- Predictions stay inductive: the service must predict each row the same whatever else is in the
  batch. `audit_transduction` and `audit_model` (below) check it against the live service.
- Bound the retries (transient errors, HTTP 429 and 5xx; never a 4xx) with backoff, and give every
  request a timeout, so a rate limit fails one call instead of a whole bag and a dead endpoint
  fails an item instead of hanging it. Fold models run in parallel, so the concurrency the provider
  allows caps `num_cpus` / the fold-fitting strategy; agree it before the run.
- Record the version the service reports under the key `api_version` in the fitted model's info
  (override `get_info()` to add `info["api_version"]`; bagging copies each child's info into the
  result), next to the server-side times and the hardware. A run takes days and the service can
  change during it: processing (`verify_method_metadata`) fails when a run's results record more than
  one `api_version` and names the datasets and splits each version served, so the older ones can be
  rerun before upload.
- Import the HTTP client inside the method that calls it, like any optional dependency, and pin the
  client package in the extra.

Check the client with `python -P -m tabarena.tools.audit_model --model <Method> --offline`: it fits
the model the way TabArena fits one bag child, with the network blocked, and lists what the first
request would carry (no key needed, nothing sent). With a key, the same command without `--offline`
runs the probes `audit_system` runs on an API system (transduction, label lookup with relabeled and
shuffled labels, a collapse under 1% feature noise, the time and fit split against
`fits_at_predict`). Paste the offline request outline into the PR. A transduction or label FAIL stops
the submission. Maintainers need an evaluation key with quota for every config on every split
(TabArena-v0.1: 816 splits, about nine fits each), the concurrency and the hardware behind the API.

Chakra-Tab is an API model that was run as an API system, a mistake we will fix in the future; it is
not a precedent for wrapping a model's endpoint as a system.

## Step 2: Pick the right base class and reference model

Choose the most similar existing model to read for detailed inspiration:

| Model type | Base class | Read this reference model |
|---|---|---|
| Torch-based foundation / pre-trained GPU (e.g. TabPFN, TabICL) | `AbstractTorchModel` with a `shared_weights` declaration | `packages/tabarena/src/tabarena/models/tabicl/model.py` (the declaration of Step 3g); `exaone_tabular/` for a library that loads inside its constructor, `tabdpt/` for a loader the constructor calls |
| Torch NN trained from scratch (e.g. TabM, RealMLP) | `AbstractTorchModel` | `packages/tabarena/src/tabarena/models/tabm/model.py` |
| Non-torch GPU model (e.g. JAX/Flax like TabFM, or any lib that manages its own device) | `AbstractModel` | `packages/tabarena/src/tabarena/models/xrfm/model.py` |
| CPU / sklearn-like (e.g. KNN) | `AbstractModel` | `packages/tabarena/src/tabarena/models/knn/model.py` |

**`AbstractTorchModel` is only for torch-based models.** Its whole purpose is the torch device
machinery — `get_device()` / `_set_device()` are abstract and the load path calls `torch.cuda.is_available()`
(so a non-torch device string like `"gpu"` would crash it). If the model is **not** torch (JAX/Flax,
or any library that manages device placement itself at the process level, e.g. via
`CUDA_VISIBLE_DEVICES` / `jax.devices()`), inherit **`AbstractModel`** even though it runs on GPU, and
just add the GPU resource attributes (`default_num_gpus`, `minimum_num_gpus`,
`_default_ag_args_ensemble_extra` with `sequential_local`, plus `_more_tags`) — do **not**
implement `get_device`/`_set_device`. `xrfm/model.py` (a GPU model on `AbstractModel`)
is the reference; `tabfm/model.py` is the JAX example.

Read the reference model file now (use the Read tool). Use it as a structural guide — you will adapt rather than copy.

Also read the annotated patterns in `references/model_patterns.md` — it contains templates for `model.py`, `hpo.py`, and `info.py`.

## Step 3: Create new files

Create these files (paths relative to the repo root):

### 3a. `packages/tabarena/src/tabarena/models/{ModelKey}/__init__.py`
Re-export the public symbols so `from tabarena.models.{ModelKey} import ...` works:
```python
from __future__ import annotations

from tabarena.models.{ModelKey}.hpo import gen_{ModelKey}
from tabarena.models.{ModelKey}.info import {ModelKey}_info, {ModelKey}_method_metadata

__all__ = ["gen_{ModelKey}", "{ModelKey}_info", "{ModelKey}_method_metadata"]
```

### 3b. `packages/tabarena/src/tabarena/models/{ModelKey}/model.py`

The AutoGluon wrapper class. Use the template in `references/model_patterns.md` section "Model wrapper template". Key points:
- Start with `from __future__ import annotations`
- Inherit from `AbstractTorchModel` (torch-based models) or `AbstractModel` (CPU models **and non-torch GPU models** — see Step 2: JAX/Flax etc. use `AbstractModel`)
- Set `ag_key`, `ag_name`, `ag_priority = 65`, `seed_name = "random_state"`, and
  `_supported_problem_types = [...]`
- Implement `_fit()` and `_set_default_params()`
- **Declare config as class attributes, not override methods** (AutoGluon 1.6). Read
  `references/model_patterns.md` → "Declare config as class attributes". Overriding
  `supported_problem_types()` is the one AutoGluon actively rejects: `verify_model` raises, so the
  model's smoke test fails. The others (`_get_default_resources`, `get_minimum_resources`,
  `_get_default_ag_args_ensemble`, `_get_default_auxiliary_params`) still work but are the old
  style. Never mutate `self.params` / `self.params_aux` after construction — it raises in 1.7.
- **Honor the `_fit` contract** (read `references/model_patterns.md` → "The `_fit` contract"). The most common review findings on new wrappers are: ignoring the provided `X_val`/`y_val` (and instead auto-splitting a second holdout), ignoring `time_limit`, hardcoding the thread count instead of wiring `num_cpus`, label-encoding + `fillna(0)` categoricals when the library handles them natively, and transductive prediction (test rows that see each other or a transform fit on them; item 6). `models/realmlp/model.py` is the reference for all of these. (In-context-learning foundation models have no train loop / no eval set, so they legitimately ignore `time_limit` + `X_val` — see `sap_rpt_oss`/`tabfm`.)
- For GPU models: also set `default_resources_physical_cores_only = True`, `default_num_gpus = 1`, `minimum_num_gpus = 1`, and `_default_ag_args_ensemble_extra` (with `fold_fitting_strategy: sequential_local` — **and `refit_folds: True` for foundation/pre-trained TFMs**; see the "Foundation models: set `refit_folds=True`" note in `references/model_patterns.md`. From-scratch NNs omit it), plus `_more_tags()` (with `can_refit_full: True`). Do **not** declare a `can_estimate_memory_usage_static` tag: AutoGluon derives it from whether you implement `_estimate_memory_usage_static`. **Only torch models** (`AbstractTorchModel`) additionally implement `get_device()` / `_set_device()`; non-torch GPU models on `AbstractModel` must NOT (they have no `.to(device)`).
- Docstring must include: description, paper title, authors, codebase URL, license
- Keep optional third-party imports (the wrapped library itself) inside `_fit` / per-method scope so importing this module never requires the optional dep at top-level
- Decide the model's untimed **warm-up** (Step 3g) while you have the library docs in hand
- **Foundation model with Hugging Face weights: always pin `revision=`** on every `hf_hub_download` / `snapshot_download` call the wrapper or its `prefetch_weights` makes, and pass the pinned file to the library where it takes a path; never resolve against the repo's moving default branch. See "Foundation-model weights: always pin the HF checkpoint revision" in `references/model_patterns.md` for how to resolve the commit.
- **Declare the same repository and commit for TabArena-v0.2**: `hub_weights = ({"repo": ..., "commit": ..., "files": (...)},)` on the model class, from the wrapper's own constants. A v0.2 run fetches the declared commit in `prepare` and runs its items with the Hub offline, and certify's `pinned_files` gate fails a Hub file the class does not declare (`tabarena/method/weights.py`; TabICL is the reference).
- **A pretrained model has a contamination tier in certify for TabArena-v0.2**: `tabflow certify --store <run store> --method <Method> --tier contamination --release <name@version>` probes the tasks of the release with numeric and categorical features only (`--datasets` names some of them), here or with `--backend skypilot` on a machine with a GPU. It is the release-wide form of `tabarena.tools.audit_contamination`. A new pretrained model needs it before it reaches the v0.2 leaderboard (R-ACCESS-8).

### 3c. `packages/tabarena/src/tabarena/models/{ModelKey}/hpo.py`

The search-space generator. By default use an **empty search space** (like TabPFN-2.6) — only add hyperparameters if the user explicitly asks or if the model has obvious tunable knobs. See template in `references/model_patterns.md` section "hpo.py template".

### 3d. `packages/tabarena/src/tabarena/models/{ModelKey}/info.py`

Defines `{ModelKey}_method_metadata: MethodMetadata` and `{ModelKey}_info: ModelInfo`. `info.py` is the single source the auto-discovery registry walks — populating it correctly is how the model becomes visible to `discover_models()`. See template in `references/model_patterns.md` section "info.py template".

Set `organization` to who develops the model (the company, lab or university, as the leaderboard should name it next to its logo, e.g. `"Prior Labs"`, `"Yandex Research"`). Take it from the paper's affiliations or the code's GitHub organization; when neither settles it, ask the user rather than guess, and leave it unset for a solo author's package. Reuse the exact spelling of an organization that already exists in another `info.py` so the leaderboard finds its logo. A new organization has no logo yet, and the leaderboard shows its initial instead: ask the user for one (square SVG or PNG of at least 128 px, transparent background, readable on a dark background) and say in the PR description that it is attached there. The file goes to the leaderboard Space at the next `update-leaderboard`, not into this repository.

Leave `leakage_evidence` / `leakage_datasets` unset. They record proven leakage of test data into a model's training (a link to the evidence, and the datasets it is proven on), which a maintainer sets later on the `ModelDescriptor` when such evidence turns up (LimiX-2, autogluon/tabarena#648): the leaderboard then warns about the model and every entrant pool gets a twin computed without it.

**When you set `ag_key`/`model_key` here, also classify the model in `get_model_family` (Step 4d)** — those keys decide the model's leaderboard family, and skipping this makes it show as ❓ Other on the website.

### 3e. Multi-file support code (optional)

If the wrapper needs helper modules (preprocessors, vendored upstream code, large internal classes), put them in a private subfolder of `packages/tabarena/src/tabarena/models/{ModelKey}/`:

- `_internal/` — for hand-written helpers (preprocessors, internal classes, adapters)
- `_vendor/` — only for code copied verbatim from an upstream project; keep the original layout/license alongside

Both subfolders need their own empty `__init__.py`. Import them from `model.py` via absolute paths, e.g. `from tabarena.models.{ModelKey}._internal.preprocessing import Preprocessor`.

### 3f. Test config and the model's own tests

There is **no per-model test file in `tests/`**. `tests/tabarena/models/test_all_models.py`
is parametrized over the model registry, so it fits the new model automatically once
its `info.py` is discoverable. It skips on `ImportError` (optional dep missing) and for
GPU-only models without CUDA.

Only touch `tests/tabarena/models/smoke_configs.py` if the model's toy fit needs
a speed-up: add one entry to `SMOKE_OVERRIDES`, keyed by the model's `MethodMetadata.method`
(the registry key), e.g. `"{ModelName}": ModelSmokeTest({"max_epochs": 1})`, or
`ModelSmokeTest(problem_types=("regression",))` for a regression-only model. If the model
fits fine with default hyperparameters on all problem types, add nothing. A wrapper that declares its
cheapness knobs as the `cheap_hyperparameters` ClassVar (Step 3g) needs no entry either: `smoke_for`
merges them into the smoke config and the warm-up dummy fit uses the same dict.

Tests specific to the wrapper (a helper's edge cases, an equivalence check between two code paths, a
save and load round trip) go into the model's own folder, never into `tests/`:
`packages/tabarena/src/tabarena/models/{ModelKey}/tests/test_*.py` plus an empty `__init__.py`. Neither
the default `pytest` (`testpaths = ["tests"]`) nor CI collects them, and the wheel leaves them out.
Run them while working on the model: `pytest packages/tabarena/src/tabarena/models/{ModelKey}/tests`.
Don't mark them `models` (the default `-m 'not models'` would deselect them on an explicit run too),
skip on a missing optional dependency with `pytest.importorskip`, and write fit artifacts to `tmp_path`.
`models/kumo_tabular/tests/` is an example. Add such tests only for logic the registry fit test does not
reach; most models need none.

### 3g. Warm-up (untimed environment warm-up): decide, don't skip

TabArena runs an untimed warm-up before every timed fit (`AbstractExecModel.warmup_fn`, dispatched
per model class by `tabarena.models.warmup.warmup_model_cls`), so one-time per-environment costs
(library imports, JIT and kernel compilation, the CUDA context, pretrained weights) stay out of
`time_train_s` / `time_infer_s` and the fit time limit. The layers are additive and run in this
order for every model; a new model declares only what the generic layers cannot see:

1. An optional `warmup` classmethod, `warmup(cls, *, problem_type=None, num_cpus=None,
   num_gpus=None, hyperparameters=None, **kwargs) -> None`, for work the declarative layers cannot
   express (a library's own kernel pre-compilation, allocator settings that must precede the CUDA
   context). References: `chimeraboost`, `mitra_v2`.
2. Torch import plus CUDA context for `AbstractTorchModel` subclasses (automatic).
3. `warmup_modules: ClassVar[tuple[str, ...]] = ("yourlib", "yourlib.submodule")`: the modules
   `_fit` and `_predict` import lazily, merged over the MRO. A `"torch"` entry also creates the CUDA
   context for a torch-backed model on plain `AbstractModel`.
4. The `ag_key` map in `warmup.py` for AutoGluon built-ins (LightGBM, CatBoost, XGBoost, ...).
5. A dummy fit and predict on a small synthetic dataset (`make_synthetic_frames`, fixed seed, no
   task data), which triggers the lazy imports, library caches and kernel loads a first fit pays.
   For a class that declares `shared_weights` (below) it also builds and registers the network the
   timed fit reuses. Opt-outs on the class: `warmup_dummy_fit = False`, `warmup_dummy_fit_kwargs`
   (`n_rows`, `n_features`, `n_categorical`, `time_limit`) and `cheap_hyperparameters` (cheapness
   knobs such as `n_estimators=1`, merged over the config; never an input of the network loader,
   since the dummy fit must build the network the real fit looks up).

| Situation | Declare |
|---|---|
| sklearn-like or lightweight | Nothing; the dummy fit covers it. |
| Torch model on `AbstractTorchModel` | `warmup_modules` with the heavy extra imports (`transformers`, ...). |
| Torch-backed model on `AbstractModel` | `warmup_modules = ("torch", "yourlib")`. References: `modernnca`, `xrfm`. |
| Library JIT-compiles kernels (numba, JAX, custom CUDA) | A `warmup` classmethod calling the library's pre-compile entry point when one exists (`chimeraboost`, whose `warmup()` needs `chimeraboost>=0.14.1`). Ask the user for the entry point and minimum version when the docs do not say. |
| Foundation model with pretrained weights | A `shared_weights` declaration (below) plus `warmup_modules` for the library. |
| The library itself blocks the warm-up or the sharing (import-time global side effect, lazy load at the first predict, load inside `__init__`, leaked global state) | A developer fix (below): the smallest workaround, headed `Developer fix`, with the upstream ask written down. |

Fairness contract (the `tabarena/models/warmup.py` module docstring is the reference): data-independent
work only; never task data, never task- or data-specific state carried into the fit, never a global
random number generator advanced.

**When the library gets in the way: the developer-fix pattern.** The warm-up and the shared weights
assume a library that imports without side effects, loads its network in one separable call and
does not touch process-global state. Several do not, and the fix belongs upstream. Do not skip the
warm-up for such a model (`warmup_modules = ()`, `warmup_dummy_fit = False` were the interim answer
for iLTM and are gone); write the smallest workaround in the wrapper instead, and mark it so it can be
found and removed later. The four shapes seen so far, with the in-tree reference for each:

| The library... | Developer fix | Reference |
|---|---|---|
| flips a global torch flag or the root logger when imported or fitted (TF32, cuDNN, `logging.basicConfig`) | import the library inside a context manager that pins the flag right after the import (one policy for every fit, whatever imported first) and restores the caller's state on exit; run fit, predict and the warm-up's import inside it | none in tree at the moment (iLTM had one until iltm 0.1.7 scoped TF32 to its own fit and predict behind `allow_tf32`) |
| builds its network only at the first predict | build it at the end of `_fit`, so the load is shared and the timed predict starts warm | `nori/model.py` (the eager `_get_predictor()` call) |
| loads the checkpoint inside `__init__`, with no `_load_model` and no `network=` argument | a `load_network(...)` function in `<model>/_estimators.py` replicating the loading half of the constructor (declared as the `shared_weights` loader), plus a constructor replica when the constructor cannot take a prebuilt network, guarded against library bumps | `exaone_tabular/_estimators.py` (TabDPT had one until layer6ai-labs/TabDPT-inference#79 merged) |
| declares no `logger` until `__init__` ran, breaks after an unpickle, or has another bug the fit path hits | the narrowest patch at the call site, idempotent, applied where the code path enters the library | none in tree at the moment |

The header is the contract: the module docstring, function docstring or comment opens with
`Developer fix` (or `Developer fix:` inline), then says what the library does, what it should offer
instead, the version the fix was written against, and the upstream issue or PR once filed. Before
writing one, ask the library's maintainers for the seam (a separable loader, a `network=` argument,
an import without side effects); file the issue or PR, link it from the header, and remove the fix
when the library ships it. TabDPT is the precedent: its constructor replica linked
layer6ai-labs/TabDPT-inference#79, and once that merged `tabdpt/model.py` declared the upstream
`_load_model` like TabICL, with the extra moved to the first release that carries it (`tabdpt>=1.3.1`).
`grep -rn "Developer fix" packages/tabarena/src/tabarena/models` lists what is outstanding.
Report every developer fix you add in Step 9.

**Foundation models share one network.** A bagged fit of an in-context model would otherwise build
the same frozen network once per fold child and once more for the refit child, inside the timed fit.
Every such library builds its network inside one call its `fit` makes: a method on the estimator
(tabpfn `_initialize_model_variables`, tabicl `_load_model`), a module function (causilo
`load_hosted_model`) or a classmethod (`Tab2D.from_pretrained`). The wrapper names that call and
the inputs that decide which network it builds; AutoGluon's `AbstractTorchModel` does the rest:

```python
from autogluon.core.models.abstract import SharedWeights

class {ClassName}Model(AbstractTorchModel):
    shared_weights: ClassVar[SharedWeights] = SharedWeights(
        loader=("somelib:SomeClassifier._load_model", "somelib:SomeRegressor._load_model"),
        key=("checkpoint_version", "model_path"),  # the loader's inputs that pick the network
        disabled_by=("kv_cache",),                  # inputs under which the library writes into it
    )
    cheap_hyperparameters: ClassVar[dict] = {"n_estimators": 1}
```

`loader` is `"package.module:Class.method"` for a method the estimator's `fit` calls, or
`"package.module:function"` (also `Class.classmethod`) for a call that returns the network; several
when the library has one class per task. `key` names the estimator attributes (method) or call
arguments (function) that decide which network is built; the device is part of the key by itself,
from the loader's `device` input or, for a loader without one, from `self.device` when `_fit` sets it
before the fit, else the fit's `num_gpus`. `disabled_by` lists inputs (names, or a predicate over the
inputs) under which the library writes into or casts the network, so that fit builds its own.
`copy_per_fit=True` is for a fine-tuning model: every fit trains a deep copy and pickles it. Nothing in
`_fit` changes: the library's own code runs on the first call in the process and registers what it
produced; every later call with the same inputs and device reuses it, the fitted model pickles without
the network and takes it back on load, `set_device` swaps registry entries, and
`get_info()["shared_weights"]` records it. Sharing is off for a fit with
`ag_args_fit={"share_pretrained_weights": False}`, per class through
`model_class_settings={"<ag_key>": {"share_weights": False}}`, and for a configuration named in
`disabled_by`; fold fitting and `refit_folds` stay the wrapper's ordinary ensemble arguments.

**The library contract.** What a library has to offer is one loader call whose inputs are estimator
parameters (checkpoint name or path, device, and any flag that shapes the network) and whose effect
is to produce the network, as a return value or as attributes it sets. Check this before integrating:
if the library loads inside `__init__` (EXAONE Tabular; TabDPT until its maintainers merged a
separable `_load_model`), ask the maintainers for a separable loader or a `network=` constructor
argument first, and only then fall back to an adapter in `<model>/_estimators.py`: a
`load_network(...)` function that replicates the loading half of the constructor (the declared
loader) and, when the constructor cannot take a prebuilt network, a constructor replica. Mark the
module as a developer fix in its docstring, say what the library should offer instead, and guard the
replica against library bumps (`exaone_tabular/_estimators.py`). A library whose `__setstate__`
re-runs its loader (tabicl) reloads shared for free; one that pickles its network (tabpfn) is covered
by the generic weightless pickle. A loader the constructor calls (tabdpt `_load_model`) works too, as
long as the keyed attributes are set before the call; an input the constructor resolves after it
(tabdpt `compile`) cannot go in `disabled_by`, so the wrapper overrides `_shares_weights` for it.
Two more requirements show only at the first pickle or reload. The registry records a function
loader's arguments to rebuild the network in another process and keeps strings, numbers, paths and
containers of them; any other object is recorded as its `repr`, which the library cannot load from.
And the weightless pickle writes the estimator's attributes without the library's own `__getstate__`,
so fitted state that only the library's protocol can pickle (a `threading.Lock`, a CUDA stream) makes
every save fail. Causilo 1.5.1 exposes such a loader and fitted runners that pickle, yet a declaration
still pickles most of its network: the runners hold the network's child modules, and the weightless
pickle detaches only the module the loader returned. Until AutoGluon also detaches the submodules of a
shared network (autogluon/autogluon#6100), `Causilo15Model` keeps causilo's own pickle and shares through a developer fix that
takes the network from the registry and hands the estimator a prepared engine (`causilo/_estimators.py`).
Before declaring `shared_weights`, check the size of a fitted model's `model_tensors.pt`: anything near
the network's size means a reference to part of it escaped the detach.
Wrappers that do not care about sharing simply declare nothing (TabDPT v1.1 and TabDPT-Turbo, whose
releases have no separable loader, TabPFN-Wide, SAP-RPT-OSS, iLTM whose library caches for itself).

`references/model_patterns.md` under "Shared pretrained weights" has the field-by-field reference;
`tabicl/model.py` is the plain in-tree case, `causilo/model.py` has function loaders with and without
a device input, `mitra_v2/model.py` a fine-tuning model, `tabdpt/model.py` a loader the constructor calls and
`exaone_tabular/` the adapter.

Tests: `tests/tabarena/models/test_shared_weights_models.py` discovers every registered class that
declares `shared_weights` and checks the declaration (well-formed, the loader resolves when the library
is installed, the keyed inputs are the loader's parameters, the named disablers switch sharing off);
nothing to register per wrapper. `pytest -m models tests/tabarena/models/test_shared_weights_models.py
-k <Model>` fits the real library twice, asserts one network, a weightless pickle that reloads and
predicts the same, and equal predictions with sharing switched off.

**Inference side.** The exec model persists the fitted model in memory around the predict timer
(`AGWrapper.persist`, through `persist_inference.persist_for_inference`) and calls an optional
instance method `prepare_for_inference(self) -> None` on every persisted object, bagged children
included. Its contract is written once, in `AbstractExecModel.pre_predict` (`exec_models/base.py`);
refer to it instead of restating it. Data-dependent first-predict work (`torch.compile` on the real
batch, kernel dispatch for the real shapes) is measured by design.

**Check it.** `python -P -m tabarena.tools.audit_warmup --model <Method>` (from the repo root) runs
the warm-up, then a fit and predict on synthetic data, and prints the warm-up report and the packages
each timed section still imported. `pytest -m models tests/tabarena/models/test_warmup_coverage.py -k <Method>`
asserts the same per registered model; `allowed_lazy_imports` on `ModelSmokeTest` is the escape
hatch and needs a comment. Both see the main process only: parallel Ray fold workers start cold, and
code vendored under `tabarena.models` is invisible to the diff. Report the warm-up decision and this
limitation in Step 9.

## Step 4: Edit existing files

Edit both locations **in a single pass** (read each file first, then edit):

### 4a. `packages/tabarena/src/tabarena/models/__init__.py`

Add a lazy entry for the new class so `from tabarena.models import {ClassName}Model` works:
```python
_LAZY_CLASSES = {
    ...
    "{ClassName}Model": "tabarena.models.{ModelKey}.model",
    ...
}
```
Also add `"{ClassName}Model"` to `__all__` and (under `TYPE_CHECKING`) to the static `from tabarena.models.{ModelKey}.model import {ClassName}Model` block, both kept alphabetised.

### 4b. `packages/tabarena/src/tabarena/models/utils.py` — no edit needed

**No longer required** (auto-registry). `get_configs_generator_from_name()` now resolves the
search space from the auto-discovered `MODEL_REGISTRY` (via `get_model_info_from_name`); there is
no `name_to_import_map` dict to update. Creating `info.py` (Step 3d) is what makes the model
resolvable by name. Leave `utils.py` untouched.

### 4c. `packages/tabarena/pyproject.toml`

The `pyproject.toml` defines a per-model extra for every supported model, plus three union extras built via **self-references** (`"tabarena[<name>]"`):

- **`benchmark`** — the curated core set used for standard benchmarking. Stable and resolver-friendly. Do **not** add a new model here unless the user explicitly says it belongs in the core set.
- **`extended`** — the layered set installed on top of `benchmark` for the broader model zoo. **This is where most new models go.**
- **`all`** — experimental union of `benchmark` + `extended` + special-cased extras like `probmetrics` (which has conflict-prone deps and is excluded from `extended` on purpose). Updated automatically via `tabarena[extended]`, so usually no manual edit needed unless the model is conflict-prone.

Always declare the pip spec exactly once in the per-model extra, then reference the model by name in the union(s). Never paste the raw `{pip_package}` into a union extra.

**Step 1 — declare the per-model extra** under `[project.optional-dependencies]`:
```toml
{ModelKey} = ["{pip_package}"]
```

**Step 2 — add it to the right union via self-reference**:

| Situation | Edit |
|---|---|
| **Default**: new extended model | Add `"tabarena[{ModelKey}]"` to the `extended` extra. |
| Core benchmark model (only if user explicitly says so) | Add `"tabarena[{ModelKey}]"` to the `benchmark` extra. |
| Model has known dependency conflicts (rare, like `probmetrics`) | Skip both `benchmark` and `extended`; add `"tabarena[{ModelKey}]"` to `all` only. |
| We reuse only a slice of a heavy library's code (`--no-deps` pattern, like `denselight` reusing LightAutoML's NN stack) | Declare the per-model extra, but leave it OUT of `benchmark`/`extended`/`all` and document the `--no-deps` install (see below). |

After this, users can install the model alone (`uv sync --extra benchmark --extra {ModelKey}`), as part of the extended set (`uv sync --extra benchmark --extra extended`), or via `--extra all`.

**`--no-deps` minimal-reuse pattern.** Sometimes the goal is to reuse only a small part of a large
library (e.g. one model class + its training loop) without pulling that library's heavy,
conflict-prone transitive tree. If the *specific* modules you import resolve using only packages
TabArena already ships (`torch`, `numpy`, `pandas`, `scikit-learn`, `catboost`, `lightgbm`,
`xgboost`, `tqdm`), then the library can be installed with `pip install <lib> --no-deps`. To check:
clone the upstream repo and trace the import chain of *exactly* the modules your wrapper imports
(package `__init__.py`s that only declare `__all__` without eager submodule imports are the enabler —
they let you reach a deep submodule without triggering the whole package). The pip extra (`{ModelKey}
= ["<lib>"]`) still names the library so the drift checker passes, but a plain `pip install
tabarena[{ModelKey}]` would pull the full tree — so keep it out of the union extras and document
the `--no-deps` install in the wrapper docstring + the pyproject comment. `denselight` is the
reference example. Keep all `<lib>` imports lazy (inside `_fit` / a private `_internal/` runner)
so model discovery never needs the optional dep.

**Step 3 — verify the per-model extra matches `info.py`** with the drift checker:

```bash
python -m tabarena.tools.sync_pyproject_extras
```

`packages/tabarena/src/tabarena/tools/sync_pyproject_extras.py` aggregates every `ModelInfo.pip_extra` from the registry and compares it against `[project.optional-dependencies]` in `packages/tabarena/pyproject.toml`, printing per-folder `OK`/`DRIFT`. Add `--check` to make it exit non-zero on drift (CI mode). Run it after editing either side so the two stay in sync.

### 4d. `packages/tabarena/src/tabarena/website/website_format.py` — leaderboard model family

`get_model_family()` decides the model's leaderboard **Type** (emoji) and **TypeName** — one of `Tree-based`, `Foundation Model`, `Neural Network`, `Baseline`, `Reference Pipeline`, or `Other`. It prefix-matches the model's `config_type` against `prefixes_mapping`. A model's `config_type` is its **`model_key`** — which defaults to `ag_key` only when `model_key` is left unset, so the two can differ: e.g. TabFM sets `model_key="TABFM"` with `ag_key="TA-TABFM"`, so its `config_type` is `TABFM`. Add the **uppercased `config_type`** to the correct family list (a leading `TA-` is stripped before matching, so the `TA-`/bare forms are equivalent):

```python
prefixes_mapping = {
    Constants.tree:           [..., "{config_type_upper}"],   # tree-based boosters/forests
    Constants.foundational:   [..., "{config_type_upper}"],   # pre-trained / in-context-learning models
    Constants.neural_network: [..., "{config_type_upper}"],   # NNs trained from scratch
    ...
}
```

If you skip this, the model falls through to `Other` (❓) on the leaderboard. The effect is only visible once the model appears on the website, but it's cheapest to set here while you have the `ag_key` in hand. Matching is by **prefix**, so when one `ag_key` is a prefix of another (e.g. `TABICL` vs `TABICLV2`), list both and keep them in the intended family. This drives only the `Type`/`TypeName` columns of the generated `website_leaderboard.csv` — the plots use a separate grouping — so an already-generated leaderboard can be re-patched in place rather than fully regenerated.

## Step 5: Auto-derived registries (no manual edit)

These pieces pick up the new model automatically once Step 3 lands — do not edit them by hand:

- `packages/tabarena/src/tabarena/models/_registry.py` — `discover_models()` walks `tabarena/models/*/info.py` and collects every `ModelInfo` found. As long as `info.py` exports a top-level `ModelInfo` instance, the model joins `MODEL_REGISTRY`.
- `packages/tabarena/src/tabarena/legacy/benchmark/exec_models/registry.py` — auto-derives `tabarena_model_registry` from `get_model_registry()`, so the new class becomes available through the AG registry on the next import.

## Step 5b: Freeze the settings history

A method's settings are kept per version in the model folder's `frozen.json` (`models/<key>/frozen.json`, one file for every method the folder registers, by name): the pipeline elements, the limits, the weights and the default config. A new model gets its first entry:

```bash
python -P -m tabarena.method.history freeze <Model> --note "First version."
```

Commit the file. Later, a change to what the model declares (a preprocessing step, a limit, a checkpoint, the default config, the search space) is a new version: run the same command with a note that says what changed. `tests/tabarena/method/test_history.py` fails while the declaration differs from the last entry, and old entries are never edited. The history does not see code, so a change in the wrapper or a new pin of the package that changes results is frozen by hand: `python -P -m tabarena.method.history freeze <Model> --code-change --note "what changed"`.

## Step 6: Lint

Run ruff on the new files (add `tests/tabarena/models/smoke_configs.py` only if you edited it):
```bash
ruff check --fix packages/tabarena/src/tabarena/models/{ModelKey}/
```

Fix any reported issues.

## Step 7: Review with independent agents

Have the integration checked by reviewers who did not write it. Follow
`references/model_review.md`: start one `general-purpose` agent per lens (leakage and cheating;
protocol and fairness; the wrapper's data path) in a single message, give each the wrapper folder,
the library unpacked at the pinned version, the paper's evaluation notes and its section of the
checklist, and leave your own conclusions out of the brief. Then read every cited line yourself,
mark each finding confirmed, plausible or rejected, fix the confirmed ones in the wrapper, and take
library-level findings to the maintainer. Run `python -P -m tabarena.tools.audit_pickle --model <Method>`
next to the agents (it fits the model on two table sizes and prints how much `model.pkl` grows per
training row) and `python -P -m tabarena.tools.audit_transduction --model <Method>` (it predicts probe
rows alone, in other batches, next to decoys and next to a duplicate, on the CPU); a `FLAG` or `FAIL`
is a confirmed finding. For an API model also run `python -P -m tabarena.tools.audit_model --model
<Method> --offline` (and without `--offline` when a key is available), see "Models behind a
closed-source API". The review's outcome goes into the Report.

## Step 8: Arena registration (optional — only if the model has been benchmarked)

If the model already has processed + uploaded benchmark results, register it in the arena collection so it appears in the benchmark. For the default `tabarena` arena, edit `packages/tabarena/src/tabarena/contexts/tabarena/methods.py` (read it first):

1. **Import** the `{model_key}_method_metadata` you defined in `info.py` in the alphabetical per-model import block (recent additions use the plain name, e.g. `from tabarena.models.nori.info import nori_method_metadata`).
2. **Add the entry** to `tabarena_method_metadata_collection.method_metadata_lst`, under the matching group comment (CPU vs neural/GPU/foundation models).

This mirrors the **`upload-method`** skill's registration step — use that skill for the full process-and-upload flow (the entry only resolves to downloadable artifacts once the results are actually uploaded).

**If the model has not been benchmarked yet, skip this step entirely** — `info.py` already declares the metadata for the registry; the collection entry is only needed when results artifacts actually exist.

### TabArena-v0.2

TabArena-v0.2 has no `methods.py`: a model joins through the ledger, and the path is in the `knowledge-tabarena`
skill, section "Add a model or a system". Three things are settled while the model is added:

- State `training_data` in `info.py` for a pretrained model: trained on real data or not, with the authors' source. Without one the answer is yes (R-ARENA-26).
- Ask the submitter, or the maintainer for a model we add, for a pick on every pipeline step with several accepted
  options: text encoder, inner validation, threshold, temperature, ensemble (R-ARENA-24). There is no default to
  fall back on silently. Propose one per step, with what it costs and whether it could reach the Pareto front.
- A submitter may propose a step that does not exist yet. It is added as a pipeline element and tested on the path
  of R-UPDATE-1. One submission is accepted at a time, so ask for the version they recommend (R-ARENA-25).

## Step 9: Report

Summarize what was created/edited:
- List new files created
- List files edited and what was added
- The warm-up decision (Step 3g): what is warmed and why (or why nothing is needed), any open
  question for the user (library warm-up entry point / version), and the worker-process limitation
- The review (Step 7): the confirmed and plausible findings with what was done about each, the
  rejected ones in a line each, and the lenses that came back clean
- For TabArena-v0.2: the picks with who made them, and the training-data flag with its source
- Note any TODOs left for the user (e.g., implementing `_predict_proba` if the library API is unclear, tuning `ag_priority`, adding a real search space later, registering benchmark artifacts after a real run)

When asked to open the PR, start its body with `🤖 Generated with [Claude Code](https://claude.com/claude-code)` (unless the user says otherwise) and use
`.github/pull_request_template.md`: a two-to-four sentence summary,
everything longer inside the collapsed `<details><summary>Details</summary>` block, the commands run
under Tests. Fill in the "Model or system submission" section for a model (delete the system lines; keep the API
lines for an API model)
and keep the closing contribution line. Do not paste this Report into the PR body; the Report is for
the chat, the PR body is for the reviewers. State the TabArena-Lite (or BeyondArena `core2k`) results
with the hardware and the entry-point script if they exist; if they do not, say so, since a
maintainer will ask (TabArena verifies submitted results by re-running them, it does not benchmark
on request). Before opening the PR, check the Lite results against the bar from Step 0: the best
variant should sit clearly above the default RandomForest (Elo 1000, the anchor; the lower end of its
Elo interval above 1000), and a model that builds on an entrant should beat that entrant (more Lite
wins than losses against it and a higher Elo). When it misses and the method has not been accepted
at a peer-reviewed venue, tell the user that maintainers close such a submission as a rule and can
make exceptions case by case. Open the PR only if the user still wants to, and put their case for an
exception in the PR description. Questions go through the issue forms in `.github/ISSUE_TEMPLATE/`.
