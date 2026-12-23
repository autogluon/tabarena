---
name: add-system
description: Add a new ML *system* to the TabArena benchmark. Use this skill whenever the user wants to integrate a whole pipeline rather than a single model — AutoML frameworks (AutoGluon, LightAutoML, FLAML, auto-sklearn), LLM-driven agents, hosted pipelines that search and ensemble behind an API (API systems such as TabPFN-3.5-Thinking), or a model run through a heavier self-managing interface (TabFM+). Triggers on "add X as a system", "benchmark the X AutoML framework", "wrap this API pipeline for TabArena", "integrate this agent". Creates the per-system folder (`system.py`, `hpo.py`, `info.py`) and picks the right `method_class` / `tags`. For a single model under TabArena's shared tuning protocol, local or behind an API (an API model), use `add-model` instead.
argument-hint: <SystemName> [<pip-package>] [<doc-url>]
user-invocable: true
---

# Add a System to TabArena

## Model or system?

Ask this first, because it decides everything else.

- **Model** — one method that TabArena tunes, using the shared search-space protocol and compute constraints. It plugs into AutoGluon, has an `ag_key`, and gets default / tuned / tuned+ensembled variants. Use the **`add-model`** skill.
- **System** — a pipeline that manages its own budget, model selection, tuning and ensembling. TabArena hands it the data and the constraints and records what comes back. AutoML frameworks, agents, hosted APIs, and models run through a self-managing interface all land here.

A useful test: if you would have to invent a search space for it, it is a model. If inventing one makes no sense because the thing does its own searching, it is a system.

Running behind a remote API does not make something a system. Local or API is how a method is implemented, and it applies to models and systems alike (the `closed-source-api` tag carries it). An endpoint that fits one model on the rows it is sent and predicts with it is an **API model**: it goes through `add-model` (its "Models behind a closed-source API" section), gets TabArena's preprocessing, bagging and out-of-fold predictions, and never sees the time limit or the metric. Only an endpoint that runs its own selection, tuning, validation or ensembling inside a budget is an **API system** and belongs here (Step 1b). TabPFN behind its API with default settings is an API model; TabPFN-3.5-Thinking, which searches inside its time limit, is an API system. Chakra-Tab is an API model that was run as a system, a mistake we will fix; do not take it as a precedent.

A fixed list of configs is not a reason to write an `ExternalSystemModel`. When the only deviation from the model protocol is the configs (a portfolio instead of the shared random search) and everything else is TabArena's own (each config bagged under the arena's validation protocol, then the greedy tuned + ensemble step over all configs, default first), integrate it with **`add-model`** as a **config-system**: the usual model folder with the configs as `manual_configs`, and `MethodMetadata.config_system(..., name="<System name>")` in `info.py`. It is run and hosted like a model, keeps its per-config predictions for simulations, and the leaderboard shows only its tuned + ensemble result, as a system (AGENTS.md "Systems").

## Layout

Every system lives in one folder at `packages/tabarena/src/tabarena/systems/<system_key>/`, mirroring `models/`:

```
systems/<system_key>/
  __init__.py   re-exports the three below
  system.py     the ExternalSystemModel subclass
  hpo.py        the SystemConfigGenerator (which configurations to benchmark)
  info.py       the SystemInfo + its MethodMetadata
```

`systems/_registry.py::discover_systems()` walks these `info` modules into `SYSTEM_REGISTRY`, keyed by `method_metadata.method`. Read `systems/autogluon/` (a framework) and `systems/tabfm_plus/` (a model through a heavier interface) before writing a new one.

Systems stay **out** of the AutoGluon model registry on purpose: no `ag_key`, no search space, and they run through the experiment bundle's `system_experiments=True` mode.

## Step 1: `system.py`

Subclass `ExternalSystemModel` (`tabarena/legacy/benchmark/exec_models/external.py`) and implement `_fit_system`, `_predict` and `_predict_proba`. Read that class's docstring for the full argument contract; the parts that matter most:

- Everything the fit needs is **passed in**, never read off `self`: the raw frames, `target_name`, `problem_type`, `eval_metric`, `validation_metadata`, the compute budget (`num_cpus` / `num_gpus` / `memory_limit` / `time_limit`) and the per-split `random_state`.
- `X` is yours to edit in place. There is no validation split; carve your own from `X`/`y` if the system wants one.
- Predictions must be inductive. A system owns its pipeline on the training data only: a test row's prediction in `_predict` / `_predict_proba` may depend only on what `_fit_system` learned from `X` / `y` and on that row, so it does not change with the other test rows, their order or the batch size. No tuning, ensembling, refitting or adaptation on the test rows, no transforms fit on them, and no test rows that attend to each other; a library with a transductive mode runs in its inductive one. The README's "Inductive predictions only" block gives the reasons (autogluon/tabarena#720), and add-model's `references/model_patterns.md` ("The `_fit` contract", item 6) what to look for.
- Add `__init__` arguments for the system's settings and forward `**kwargs` to `super().__init__`. Those arguments are what the config generator varies.
- The compute and time budgets are **not** init knobs. They come per split from the runner, so every system is held to the same constraints.
- A system must honour those budgets, not only accept them. Forward `time_limit` to the library as its fit budget, minus the time the wrapper spends before the call and with headroom for the steps after the library's last deadline check (a final refit, an ensemble or blend, saving). The search then stops inside the limit and keeps stopping early when the limit is cut, which is what lets us stop a system early and run it under several budgets (BeyondArena runs systems with 8 h, TabArena-v0.1 with 1 h). Pass `num_cpus` / `num_gpus` as the library's thread and device counts instead of `n_jobs=-1` or every visible GPU, forward `memory_limit` when the library has a setting for it, and forward `random_state` as its seed. When the library has no time or memory setting, ask the authors for one before the run; a gap that remains is named in the class docstring and the PR (Hyperbox, autogluon/tabarena#795, added `time_limit` to its library for this; it has no memory setting).
- Add `cleanup` to free files and memory. Only delete a directory you created; an explicitly passed `path` belongs to the caller.

Keep the library import inside `_fit_system` (or the method that needs it), never at module top level, so an install without the extra still imports.

A system's environment work is its own. TabArena adds no system-specific warm-up, persist or checkpoint prefetch code: a system that imports its stack, downloads checkpoints or loads from disk inside its fit or predict is measured the way it ships (the `AutoGluonSystemModel` docstring spells this out for AutoGluon). Two generic hooks exist, documented in the `ExternalSystemModel` docstring:

- Warm-up: a system may declare `warmup_modules = ("yourlib",)` and/or `warmup_torch_device = True`; that is import and CUDA-context work only, and the synthetic dummy fit is off for systems. Do not write per-system warm-up logic.
- `uses_ray`: a class variable, False by default. Set `uses_ray = True` when any code path of the system can start Ray (`systems/autogluon/system.py` does, since its presets bag in parallel); the SLURM worker starts the Ray runtime only for fits that answer True, so a wrong False starts Ray inside the timed fit with the library's defaults. A system whose answer depends on its config overrides the `uses_ray_for` classmethod instead; a method named `uses_ray` fails at import.

`SystemInfo.prefetch_weights` is a hook for the system's own tooling; the benchmark setup does not call it, and `offline_weights="auto"` stays off while a system is selected because its checkpoints are not prefetched.

## Step 1b: API systems

First confirm it is an API system and not an API model (see "Model or system?"): ask the submitter what the
endpoint does with the time limit and the metric. When it fits one model and ignores both, use `add-model`.

A system that calls a remote service (`tags=("closed-source-api",)`) sends the training table and the
test features to code nobody can read, while every TabArena dataset is public. The wrapper is the
only part maintainers can inspect, so it is held to this contract:

- The key comes from an environment variable read at call time; it is never an init argument, a
  config value or a default in the code. The endpoint may default to the public URL.
- A request carries the training features and target, the test features, the target name, the
  problem type, the metric, the time limit and the config. Never anything that names the task or
  the split (dataset name, OpenML ids, fold, repeat) and never a target column next to test rows.
- Prefer separate calls: fit in `_fit_system` (training data only, returns a model handle), predict
  in `_predict` / `_predict_proba`. The fit then never sees the test rows and the timings split the
  way they do for every other entrant. An API that only offers one `fit_predict` call is accepted,
  but its whole fit is timed as inference (`time_train_s` near zero): set `fits_at_predict=True` in
  `MethodMetadata.system(...)`, so loaded results charge the prediction call to the train time too
  and the leaderboard marks that train time with a †. Say so in the PR. Such a call sees the test
  features next to the training data, and must still predict each test row inductively (Step 1).
- Forward `random_state` when the API takes a seed, and `time_limit` as the fit budget. BeyondArena runs
  systems with 8 h (models: 4 h), so the budget the API accepts must reach that far or be capped at the
  API's own maximum, which the run's log entry then names.
- Bound the retries (transient errors, HTTP 429 and 5xx; never a 4xx) and give the request a
  timeout above `time_limit`, so a dead endpoint fails an item instead of hanging it.
- Record what the server reports in `get_metadata()`: the model or API version under the key
  `api_version`, server-side fit and predict time, the hardware. The runner stores it in `results.pkl`
  (`method_metadata`), which is how a later reader tells which version of a changing service produced
  a result, and processing fails when a run's results record more than one `api_version` (it names
  the datasets and splits each version served, so the older ones can be rerun).
- Import the HTTP client inside the method that calls it, like any optional dependency.

In `info.py`, `compute` is the provider's hardware (processing accepts the CPU client node that the
raw results record, with a warning), `license` is the terms of service plus the licenses of any
models served behind the API, and `commercial_use` is False when one of those models is
non-commercial: ask the submitter what runs behind the endpoint. `organization` is who develops the
system (a company, lab or university, spelled as in other `info.py` files so the leaderboard finds
its logo); ask the submitter when the paper or repository does not settle it. A new organization
has no logo yet: ask the submitter to attach one to the PR description (square SVG or PNG of at
least 128 px, transparent background, readable on a dark background), which maintainers add to
the leaderboard Space at the next `update-leaderboard`.

Maintainers also need, before the benchmark run: an evaluation key with quota for every config on
every split (816 per config on TabArena-v0.1, plus about 30 calls for the audit), the concurrency the
provider allows, and the hardware behind the API.

Check the client with `python -P -m tabarena.tools.audit_system --system <SystemName> --offline`: it
lists what the client sends with the network blocked (no key needed, nothing sent). With a key, the
same command without `--offline` probes the API for transduction and label lookup (see the module
docstring), and its `fit-split` result warns when the measured fit and `fits_at_predict` disagree.
A transduction FAIL stops the run: like every entrant, an API must predict inductively (Step 1).

A provider can ask for a pre-launch run (README, "Submission process"): the API version is served in production but
not announced yet. Then the integration stays on a private branch rather than a pull request until the launch date
the provider names, the client pin is the release that will be public on that date, and nothing about the version
goes into an issue, a commit message or a comment before it. The rest of this guide applies unchanged.

## Step 2: `hpo.py`

```python
gen_<system_key> = SystemConfigGenerator(
    model_cls=<SystemName>SystemModel,
    name="<SystemName>",          # a system has no ag_name/ag_key, so this is required
    manual_configs=[{}, {"preset": "high_quality"}],
)
```

Each config becomes one benchmarked variant. Prefer a small set of meaningful presets over a search space: the point of a system is that it searches for you.

## Step 3: `info.py`

```python
<system_key>_method_metadata = MethodMetadata.system(
    method="<SystemName>",
    name="<SystemName>",
    suite="tabarena-<YYYY-MM-DD>",   # required, must differ from `method`
    compute="cpu" | "gpu",
    date="<YYYY-MM-DD>",
    date_introduced="<YYYY-MM>",
    reference_url="...",
    organization="...",              # who develops the system, as the leaderboard names it by its logo
    license="Apache-2.0",            # what governs using the system, incl. every bundled model's weights
    commercial_use=True,             # False when any bundled component is non-commercial (e.g. TabPFN-3)
    tags=(),                         # see below
    verified=False,                  # until signed off
)

<system_key>_info = SystemInfo(
    system_cls=<SystemName>SystemModel,
    config_generator=gen_<system_key>,
    method_metadata=<system_key>_method_metadata,
    pip_extra=("<package>==<version>",),
    prefetch_weights=None,           # optional hook for the system's own tooling; the benchmark setup does not call it
)
```

`MethodMetadata.system(...)` fixes `method_type="baseline"` (a system's raw results are recorded that way by the runner) and sets `method_class="system"`. `SystemInfo` asserts the latter, so a misdeclared system fails at import instead of misclassifying on the leaderboard.

### Choosing tags

`tags` is what lets a reader rule a system out, and it decides which entrant pools it competes in (`evaluation/entrants.py`). Only two values exist; ask the user when either is unclear rather than guessing.

| tag | when | effect |
|---|---|---|
| `with-llm` | an LLM is involved anywhere, agents included | competes only where the `llm` category ("🤖 Systems with LLMs") is selected |
| `closed-source-api` | runs behind a remote API we cannot inspect | also needs the `api` category ("🔒 Closed-source APIs") selected |

The API category is an axis of its own and covers API models too: selecting `api` alone adds the API models and no system, and an API system needs its system category as well. A system without `with-llm` needs `open` ("📊 Systems"), one with it needs `llm`, and each tag it carries needs its category, so it never appears on the strength of a property the reader excluded. The folder key `open` predates the API axis and means "systems without an LLM".

No tags means local and LLM-free, which is the common case (AutoGluon, LightAutoML, FLAML, TabFM+) and puts the system in the `open` category. The two tags are independent: an open-source agent is `("with-llm",)` (pool `llm`), and a hosted non-LLM pipeline is `("closed-source-api",)` (pool `open_api`). Each combination of categories is published as its own pool, so a new category doubles the artifact count.

If the system needs a property neither tag covers, do not invent one inline. Add it to `MethodTag` in `models/_method_metadata.py`, give it presentation in `website_format.TAG_SPECS`, and decide which pools admit it in `evaluation/entrants.py`. All three or none, otherwise it will not render.

## Step 4: the pip extra

Add the system's dependency to the `[project.optional-dependencies]` block in `packages/tabarena/pyproject.toml`, matching `SystemInfo.pip_extra`.

## Step 5: register and verify

- Add the metadata to `tabarena_method_metadata_collection` in `contexts/tabarena/methods.py` once results exist (see the `upload-method` skill for processing and hosting them).
- `pytest tests/tabarena/systems/ -q` — the registry test checks the new system is discovered and declares `method_class="system"`.
- `python -P -m tabarena.method.history freeze <System> --note "First version."` writes the first entry of the system's settings history (`systems/<key>/frozen.json`); commit it. A later change to what the system declares is a new version with a note, and `tests/tabarena/method/test_history.py` fails until it is frozen; a change in its code or pin is frozen by hand with `--code-change --note`.
- `ruff check` **and** `ruff format --check` on every touched file.
- Read where the library checks its deadline (Step 1) and name the phases that run without a check, such as preprocessing, a single long boosting round or a final refit. A system that can overrun its limit by more than that headroom on a large table fails those items at the run's hard deadline.

A system receives the group and time columns of a grouped task (`test.groups`, `test.time`) and the
task's grouping context in `test.info.grouping_context`. It may read the rows of a row's own group
only as that context allows (`none`: no other row; `all_rows`: the group's rows in the same call;
`past_rows`: the group's rows up to the row's time), never rows of other groups, never the order of the
rows in the call, and never the group names as a feature (a model may read the group as a hashed key through the `GroupKey` step of an entrant; add-model's `references/model_patterns.md`). Under `none` the frames a registered system
gets have no group columns at all. Certify's fast tier checks this with the `respects_groups` gate
(add-model's `references/model_patterns.md`, item 6, the paragraph on grouped tasks).

The run hands every method its rows in a seeded random order, named by ids that carry no order
(`tabarena/run/row_ids.py`), and maps what comes back to the row positions. A system therefore reads no
time from the index or the row order. A system validates as it chooses. For that, a registered system gets
`self.task_info` (every column role) and `self.fit_roles` (the role columns of the fit rows, a time that
dates the label, units, entities and weights included) for the length of `_fit_system`. A system that
would rather validate on the run's own inner folds sets `uses_run_folds = True` and then gets
`self.fold_of`, one fold number per row of `X` on a task with groups, a time or entities. The AutoGluon
system does, because AutoGluon's `groups` option makes one fold per group.

For a hosted API, add the offline audit (Step 1b) to the verification and paste its request outline
into the PR.

There is no per-system fit test. Tests specific to the system, if any, go into `systems/<key>/tests/` (with an empty `__init__.py`), outside the default suite and CI, as for models (add-model, Step 3f). Verify the wrapper with the quickstart in `examples/benchmarking/run_quickstart_tabarena_system.py`, which runs two configs of the demo system on the small datasets' first split (`examples/beyondarena/run_quickstart_beyondarena_system.py` is the BeyondArena counterpart and runs the shipped AutoGluon wrapper).

### TabArena-v0.2

On TabArena-v0.2 a system joins through the ledger and not through `methods.py`; follow the `knowledge-tabarena`
skill, section "Add a model or a system". A system validates and post-processes on its own, so it picks no inner
validation, threshold, temperature or ensemble. Ask for the picks that remain (R-ARENA-24), and state
`training_data` (trained on real data or not, with a source) when the system or a model inside it is pretrained (R-ARENA-26).

## Step 6: Report and open the PR

Summarize the new files, the edited files, the chosen `tags` and why, and the open TODOs (results,
`verified`, the `methods.py` registration once artifacts exist).

When asked to open the PR, start its body with `🤖 Generated with [Claude Code](https://claude.com/claude-code)` (unless the user says otherwise) and use
`.github/pull_request_template.md`: a two-to-four sentence summary,
everything longer inside the collapsed `<details><summary>Details</summary>` block, the commands run
under Tests. Fill in the "Model or system submission" section for a system (delete the model lines)
and keep the closing contribution line. Do not paste the Report into the PR body; the Report is for
the chat, the PR body is for the reviewers. State the TabArena-Lite (or BeyondArena `core2k`) results
with the hardware and the entry-point script if they exist; if they do not, say so, since a
maintainer will ask (TabArena verifies submitted results by re-running them, it does not benchmark
on request). Questions go through the issue forms in `.github/ISSUE_TEMPLATE/`.

## What happens on the leaderboard

The system appears under the 📊 **System** family, typed from `method_class` rather than from its name, with a chip per tag (🔒 for `closed-source-api`, the same chip an API model gets). In the figures an API system keeps the System colour (the darker `with-llm` shade if it uses LLMs) and, like every API method, gets a dashed marker outline. It shows up in whichever entrant pools admit it, and its presence changes every other entrant's Elo and Improvability in those pools, since both are measured against the field.
