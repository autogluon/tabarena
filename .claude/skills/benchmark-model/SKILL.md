---
name: benchmark-model
description: Run one already-integrated model on the TabArena benchmark, from a local smoke fit to the cluster run and the evaluated leaderboard. Use this skill whenever a maintainer wants to benchmark a model that is already in the registry or in an open PR, e.g. "benchmark TabM", "run Nori on the cluster", "benchmark https://github.com/autogluon/tabarena/pull/700", "create a setup/eval script for DenseLight", "launch <model> on TabArena and evaluate it". Takes whatever the maintainer gives, usually a PR link, a model name, a link to the model's repository or paper, or nothing when the conversation already names the model, and derives the registry name, benchmark name, config count and hardware from it. It first asks whether Claude should drive the run end-to-end here (launch, monitor, evaluate, report) or hand the launch and monitoring to the maintainer, then scaffolds a single `tmp_scripts/run_<model>.py` at the repo root with `smoke`, `setup` and `eval` subcommands sharing one benchmark_name + paths. Defaults to the full TabArena-v0.1 task set with all configs (0 for foundation models without a search space) on a SkyPilot job pool (`--scheduler slurm` for the SLURM cluster), resolves the run venv to the one importing this checkout, installs the model's pip extra into it, smoke-fits the model locally (on the CPU when no GPU exists, GPU models included), and requires `fake_memory_for_estimates` set to the card's VRAM for every GPU model (asks when not inferable). In end-to-end mode it applies the pool and launches the jobs (or the sbatch command(s)), reports the percentage of work left at regular intervals while checking for failed items, then runs the eval with all figures for the default subsets and reports the leaderboard with the new model highlighted (also box-labeled in every Pareto figure). Also runs registered systems, and for hosted APIs (`closed-source-api`) audits the client and probes the API for cheating (`tabarena.tools.audit_system`) before a single-node run from an on-demand CPU node. A model that was not integrated in this session, above all one from a contributor's PR, is first reviewed by independent agents for cheating, leakage and protocol violations (the add-model skill's `references/model_review.md`), and fixes on top of the PR follow the add-model skill's conventions. Complements `add-model` (integrate a model) and `upload-method` (publish its results).
argument-hint: <PR link, model name, or repository link; empty when the conversation names the model> [slurm | lite | <n_configs>]
user-invocable: true
---

# Benchmark a Model on TabArena

This skill takes **one already-integrated model** from "it is in the registry" to "here is its
TabArena-v0.1 leaderboard". It scaffolds a throwaway script, installs what the model needs into
the run venv, smoke-fits the model on this machine, launches the cluster run (a SkyPilot job pool by
default, the SLURM cluster on request), follows it to the end, evaluates the results and reports the
leaderboard with the new model highlighted. The maintainer chooses up front whether Claude drives the
cluster part or hands it over.

The script is **one** file, `tmp_scripts/run_<model>.py` at the repo root, with three subcommands:

| Subcommand | What it does | Where it runs |
|---|---|---|
| `smoke` | fits the model on AutoGluon's toy datasets (the registry smoke test without its GPU skip) | this machine, CPU when there is no GPU |
| `setup` | materializes tasks, checks the cache, writes the `JobBatch`, stages the run in the bucket (SkyPilot) or writes the job JSON (SLURM), prints the launch commands | the head node (this machine) |
| `eval` | post-processes the raw results, builds the leaderboards, writes every figure for the default subsets | this machine |

`setup` and `eval` must use the *same* `benchmark_name` and `PathSetup` (`workspace` +
`python_path`) because `eval` reads what `setup`'s jobs wrote. Both are defined once at the top of
the file (`BENCHMARK_NAME`, `WORKSPACE`, `PYTHON_PATH`, `MODEL`, `NUM_CONFIGS`), so they cannot
drift. The file is self-contained (no hidden helpers) so its `setup()` body can be pasted into
`packages/tabflow/BENCHMARK_LOG.md`, and it lives in `tmp_scripts/`, which `.gitignore` excludes.

The golden template is [`references/run_benchmark_template.py`](references/run_benchmark_template.py).
Copy it and fill the `<...>` and `# EDIT` markers; do not hand-write the structure. A registered
system, and in particular a hosted API, follows [Systems and hosted APIs](#systems-and-hosted-apis)
and its template [`references/run_api_system_template.py`](references/run_api_system_template.py). The progress
watchers for the cluster run are [`references/sky_progress.sh`](references/sky_progress.sh) (SkyPilot) and
[`references/slurm_progress.sh`](references/slurm_progress.sh) (SLURM).

## Step 0: Resolve the model from what the maintainer gave, and choose the mode

The input is short, not a filled-in spec: a link to a TabArena PR (or `#<n>`), the model's name, a
link to its repository, paper or Hugging Face page, or nothing when the conversation already names
the model (the one `add-model` just integrated, the PR under discussion). Here it is:
`$ARGUMENTS`. Resolve `MODEL` from it, take the defaults in the table for everything else, and
state them in the plan. The maintainer overrides any default in the same message (`slurm`, `lite`, a
config cap, a benchmark name, another card), so ask only for a genuine judgment call.

Resolving `MODEL`:

- A TabArena PR: `gh pr view <n> -R autogluon/tabarena --json title,body,files,headRefName,headRepositoryOwner,maintainerCanModify`.
  The `models/<key>/info.py` the PR adds names the model, and `MODEL` is the `method` of its
  `method_metadata`; a `systems/<key>/info.py` makes it a system. Fetch the head into a local branch
  and check it out before reading or running anything (Step 1b), so the run imports exactly what the
  PR contains. Keep the hardware and the self-reported numbers from the PR body for the report.
- A name: match it case-insensitively against the registry (`get_model_registry()`: the method,
  `display_name` and `ag_key` of each entry) and list the candidates when more than one fits.
- A repository, paper or Hugging Face link: grep `reference_url` and `pip_extra` in
  `packages/tabarena/src/tabarena/{models,systems}/*/info.py` for it; when main has no match, look
  for an open PR that adds the model (`gh pr list -R autogluon/tabarena --search <name>`) and continue
  as for a PR. A model that is in neither is not integrated yet: switch to the `add-model` skill.
- Nothing: the model the conversation integrated or discussed last; name it in the plan.

| Input | Example | Default / source |
|---|---|---|
| `MODEL` | `"TabM"` | resolved above; Step 1 verifies it against the registry |
| `BENCHMARK_NAME` | `"tabm_26062026"` | `<model key lowercased, no separators>_<DDMMYYYY>` with today's date |
| `NUM_CONFIGS` | `"all"`, `0` | `"all"` (default config plus the full HPO search space) when the model has a search space; `0` when it has none (foundation models with a frozen recipe). Only a capped int when the maintainer asks for one. |
| task scope | full / lite / regression | `TaskSubset()`, the full task set, all splits. `TaskSubset(subset="lite")` only when the maintainer asks for a first-split trial. A regression-only model gets `TaskSubset(subset="regression")`, a classification-only one `TaskSubset(subset="classification")`. |
| `--scheduler` | `skypilot-pool`, `skypilot`, `slurm` | `skypilot-pool`: a SkyPilot job pool of spot VMs, the venv built once per worker. A GPU model gets an RTX PRO 6000 (`g4-standard-48`, 96 GB VRAM), the card of the SLURM GPU partition; a CPU model the 16 vCPU / 64 GB shape of the SLURM CPU partition. `skypilot` runs the same plan as one managed job per spot VM, `slurm` as an array on the GCP SLURM cluster (`GCPSlurmSetup`, partitions below); take either only when the maintainer asks. SkyPilot needs the cluster's `sky` CLI with `SKYPILOT_API_SERVER_ENDPOINT` set (login nodes preset it) and `sky check gcp` once per machine; `HF_TOKEN` in the shell only for gated weights that the setup could not seed into the bucket. |
| pool name, workers | `"tabm-2606"`, `32` | a pool name of its own per run, `<model key>-<DDMM>`, at most 22 characters (Step 5); 32 workers for a GPU model with one item per bundle, 100 workers with `bundle_size=10` for a CPU sweep |
| spot region | `("gcp/us-east1", "gcp/us-west1")` | SkyPilot only: the template's `CHEAP_SPOT_REGIONS`, the cheapest spot regions for an RTX PRO 6000 (about 35% below the regions the cluster picks by itself), pinned with `SkyPilotSetup(infra=...)` for jobs of short items. A job of multi-hour items (BeyondArena tables above 100k training rows) keeps the default placement in a pool of its own. Check the prices before the launch (Step 5, "Spot region"). |
| GPU partition | `"gpurtxpro6000flex"` | `--scheduler slurm` only: the `GCPSlurmSetup` default (RTX PRO 6000, 96 GB). `gpurtxpro6000spotinteractive` is the same card on spot capacity. Ask only when a bigger card is needed. |
| CPU partition | `"cpun416mtspotinteractive"` | `--scheduler slurm` only: 16 vCPUs / 64 GB, the partition the CPU tree boosters were timed on; `bundle_size=2` |
| `fake_memory_for_estimates` | `96` | required for every GPU model: the card's VRAM in GB (Step 1a), 96 for the RTX PRO 6000 of both schedulers. Ask when another card is used and its VRAM cannot be determined from context. |
| `PYTHON_PATH` | `~/.venvs/tabarena_<...>/bin/python` | the venv whose `tabarena` imports **this** checkout (Step 2). Never assume a name. |
| `WORKSPACE` | the shared cluster workspace | the template value unless the maintainer names another |

Then ask the mode question with `AskUserQuestion`, in the same call as the VRAM question when that
one is needed:

1. End-to-end here (recommended): Claude runs `setup`, launches the run (applies the pool and
   launches its jobs, or submits the `sbatch` command(s)), monitors it until it finishes (progress at
   regular intervals, failed items triaged, missing items relaunched after a fix), runs `eval`, and
   reports the leaderboard.
2. Hand-off: Claude does everything up to and including `setup`, then hands over the launch commands
   and the monitoring commands; the maintainer launches and watches the jobs and comes back for
   `eval`.

Do not ask about the config count or the task scope; the defaults above are the benchmark
protocol. Mention them in the plan so the maintainer can object.

## Step 1: Introspect the model registry

When `MODEL` is not in the model registry but in `tabarena.systems` (`systems/<key>/`), it is a system:
switch to [Systems and hosted APIs](#systems-and-hosted-apis) now.

Given `MODEL`, read the model's folder `packages/tabarena/src/tabarena/models/<key>/` and derive:

| Derived value | Where to read it | Drives |
|---|---|---|
| compute (`"cpu"` / `"gpu"`) | `info.py`, `MethodMetadata(compute=...)` | GPU: `resources={"num_gpus": 1, "fake_memory_for_estimates": <VRAM>}`, `name="gpu"`. CPU: no resources dict, `name="cpu"`, `SkyPilotSetup(bundle_size=10, workers=100)` (SLURM: `GCPSlurmSetup(cpu_partition=..., bundle_size=2)`). |
| problem types | `model.py`, the `_supported_problem_types` class attribute (absent means all three) | the eval `subsets`: all types gives `[[], ["binary"], ["multiclass"], ["regression"]]` (`[]` is the full set); regression-only gives `[["regression"]]` plus `task_subset=TaskSubset(subset="regression")`; classification-only gives `[[], ["classification"], ["binary"], ["multiclass"]]` plus `task_subset=TaskSubset(subset="classification")`, since a model missing from the bundle's `DEFAULT_MODEL_CONSTRAINTS` is otherwise scheduled on the regression tasks and fails there (`[]` then imputes it on regression; `["classification"]` is the view it ran on) |
| HPO search space | `info.py`, `search_space` (a `gen_<key>` generator); empty or absent means no HPO | `NUM_CONFIGS`: `"all"` with a search space, `0` without |
| pip extra | `info.py`, `ModelInfo(pip_extra=...)`, and the matching extra in `packages/tabarena/pyproject.toml` | Step 2 installs it |
| weights prefetch | `info.py`, `ModelInfo(prefetch_weights=...)`; not `None` means foundation model (so does a `shared_weights` declaration on the class) | a docstring note; `setup` prefetches the checkpoint on the head node before emitting jobs |
| static memory estimate | `model.py` implements `_estimate_memory_usage_static` | whether `fake_memory_for_estimates` can cap fold parallelism (Step 1a caveat) |
| device selection | `model.py` reads `num_gpus` (falls back to CPU by itself) or a `device` hyperparameter | `SMOKE_EXTRA_HYPERPARAMETERS = {"device": "cpu"}` in the script when the wrapper must be told and this machine has no CUDA device |
| smoke config | `tests/tabarena/models/smoke_configs.py`, `SMOKE_OVERRIDES[<MODEL>]` | the `smoke` subcommand reuses it; nothing to copy |

Prefer reading the files over importing the model. Once the venv from Step 2 is ready you can
confirm in one line:

```bash
$PY -c "from tabarena.models.utils import get_model_info_from_name as g; i=g('<MODEL>'); print(i.method_metadata.compute, i.pip_extra, i.prefetch_weights is not None or getattr(i.model_cls, 'shared_weights', None) is not None, i.model_cls.supported_problem_types())"
```

## Step 1a: GPU model means `fake_memory_for_estimates` is set

Every GPU job carries `"fake_memory_for_estimates": <VRAM_GB>` in its `ModelJob.resources`.
AutoGluon budgets parallel bagging folds by comparing the model's memory estimate against the
reported memory limit (node RAM by default) and never accounts VRAM. On a RAM-rich node eight
folds co-schedule on one card and OOM it; this killed every APSFailure fit of the first TabM run.
Reporting the VRAM as the budget makes the same arithmetic cap folds by VRAM, and RAM-wise it
only makes the budget more conservative, which is safe on the VRAM-smaller-than-RAM nodes we use.

Determine `<VRAM_GB>` from the card: the SkyPilot default `RTXPRO6000:1` and the SLURM partitions
`gpurtxpro6000flex` and `gpurtxpro6000spotinteractive` are RTX PRO 6000 cards with 96 GB. Otherwise
take it from the maintainer's request (`sky gpus list` for another SkyPilot accelerator) or the node
notes in `packages/tabflow/src/tabflow/legacy/setup/resources.py` (`BeyondArenaResourcesSetup`:
40/80/96 GB nodes). If the card's VRAM cannot be determined from context, ask; never guess.

CPU models never set it (their estimate must be compared against real RAM). The cap works through
the model's estimate: a wrapper without `_estimate_memory_usage_static` (TabFM, TabSwift) falls back
to a small data-size estimate and keeps eight parallel folds regardless. Still set the value, and
tell the maintainer to sanity-check per-fold VRAM times eight, or pin `num_folds_parallel` via
`ag_args_ensemble`, before launching.

## Step 1b: Review a model you did not integrate

When the model was integrated in this session with the `add-model` skill, its Step 7 already ran the
review below; go on to Step 2. Otherwise, and always for a model from a contributor's PR, review it
before anything is launched.

Check eligibility first, from the PR body. The leaderboard tracks the state of the art, and the
TabArena paper asks new models for promising TabArena-Lite results (Appendix E.2). Compare the
self-reported Lite results with the current Lite leaderboard (`splits="lite"`). Two findings call for
the maintainer when the method has not been accepted at a peer-reviewed venue:

- Its best variant does not clear the default RandomForest (Elo 1000, the anchor): the lower end of
  its Elo interval is at or below 1000.
- It builds on an entrant already on the leaderboard (a fine-tune of its checkpoint, a new head or
  readout on its backbone, a fixed configuration of it), and that entrant wins on most Lite datasets
  and has the higher Elo.
- It adds a second entry on the same base model as another entry, from this PR or an earlier one (a
  "Fast", "Light" or "Mini" variant), and the variant has no architecture of its own. Check this
  from the checkpoints, not from the PR text: load both and compare the parameter count, the tensor
  shapes and the relative L2 change of each tensor. Same shapes with near-identical weights, or a
  variant that differs only in ensemble size, context size or other inference settings, is a
  configuration of the same model. A different file hash proves nothing: EXAONE-Tabular-1.5-Fast
  (#798) shipped files with other hashes whose classifier weights differed by 0.02%, and it was
  benchmarked before anyone compared them. Such a variant gets no entry without the maintainer's
  sign-off; drop it from the run.

Then stop before the review and the run, and give the maintainer the comparison and any case for an
exception the PR makes. The findings only raise the question; the rule allows exceptions case by
case, and the maintainer makes the call. When they close the PR, draft the closing comment for them
to post: it names the comparison, points to the paper's bar, and invites a resubmission once the
method is accepted at a peer-reviewed venue. When they make an exception, go on with the review. The
precedents are autogluon/tabarena#616 (did not beat a tuned KNN), #735 (4 wins and 47 losses against
Kumo Tabular Small, the model it builds on, with an Elo of 1297.6 against 1836.8) and #736 (1022.6
Elo, inside the interval of the default RandomForest), and for a variant of the same model #754 (Causilo
1.5 Light, one member: no entry) and #798 (EXAONE-Tabular-1.5-Fast, one member and near-identical
weights: no entry). Launch nothing until the maintainer decides.

Get the code first. For a PR, read it with `gh pr view <n> -R autogluon/tabarena` and
`gh pr diff <n>`, and fetch the head into a local branch (`git fetch origin pull/<n>/head:<branch>`,
through the SSH bypass on this box) so the run imports exactly what the PR contains. Then run the
review of the add-model skill, `.claude/skills/add-model/references/model_review.md`: one reviewer
agent per lens (leakage and cheating; protocol and fairness; the wrapper's data path), started in one
message, each given the wrapper folder, the PR diff, the library unpacked at the version the PR pins
and the paper's evaluation notes, and none of your own conclusions. Verify every finding against the
code before you report it. A blocker stops the run until the maintainer decides. Run
`python -P -m tabarena.tools.audit_pickle --model <Method>` alongside them: a `FLAG` (the fitted
model's pickle grows with the training rows) costs every item of the run time and the large tables
their RAM, so fix it before the launch, not after (Seldon, #701, ran twice; see add-model's "Keep the
cache out of the pickle").

A finding that inflates the train or predict time gets the same treatment, even when the predictions do
not change and the review found no blocker. Typical findings: work thrown away on pickling and redone at
predict, weights loaded again on every call, query batches far smaller than the card needs. The run's
times are half of its result: the time axis of every Pareto figure, and a column of the leaderboard. A
time cost that comes from the wrapper or the library's handling, not from the method, puts the model in
the wrong place there, and the times can only be corrected by running everything again. Before the launch,
measure it: a probe of the fitted model before and after a pickle round trip, or the cost per call against
the closest hosted model of the same kind. Then bring it to the maintainer with the numbers as a decision,
never as a caveat in the review: ask the authors for a fix first, fix it in the wrapper, or run as it is
and accept the inflated times. RefineICLV2 (#833) is the precedent. The library dropped its fitted context
cache on pickle, so every predict after a load encoded the training context again. The review noted it,
the run went ahead, and inference came out at 0.84 s per 1K rows against 0.15 s for Kumo-Tabular-Medium,
which uses the same architecture. A probe made after the run cut one predict from 15.5 s to 1.4 s with
identical predictions, so the run gave a valid Elo but times that needed a second run.

Fixing what the review finds, on top of the PR, follows the add-model skill and its
`references/model_patterns.md`, which hold the conventions a wrapper is held to: the `_fit` contract
(the passed `X_val`, `time_limit`, `num_cpus` / `num_gpus`, `seed_name`, global state), base-class
choice, the warm-up declarations (`warmup_modules`, `cheap_hyperparameters`, `shared_weights`), the
`Developer fix` header for library workarounds, pinned versions and HF revisions, `info.py` metadata,
and the leaderboard family in `website_format.py`. Commit fixes to the PR branch only when the user
asks for it, and draft review comments for the user to post (Step 7 has the rule for any write to a
PR).

The check the reviewers start with, and the one most often missed, is tuning on the model's own
splits. Read the wrapper's `_fit` and the library calls it makes for any step that tunes or selects on a
split of the training data instead of the `X_val` / `y_val` TabArena passes: a hyperparameter
search, an internal cross-validation or hold-out split, or ensemble or candidate weights solved on
rows held out of `X`. Model submissions may not do this. When you find one, stop before Step 2 and
raise it with the maintainer, quoting the lines and saying what they fit on. List the options from
autogluon/tabarena#637: submit it as a system (`add-system`), use a version or checkpoint without
the step, or change the wrapper so the step runs on the passed `X_val` / `y_val`, the way a
fine-tuning API takes an eval set. Launch nothing until the maintainer decides. A PR description
that mentions a hold-out is the quickest tell (#637: "fits its candidate/ensemble weights on a
single 20% hold-out split"), but read the code, because a library can do it without the PR saying
so. Early stopping on `X_val` is fine, and so is an in-context model that ignores `X_val`.
EXAONE-Tabular's regression hold-out was accepted by oversight and is no precedent.

The second check is transductive prediction. A test row's prediction may depend only on the training
data and that row, so read the library's predict path for test rows that attend to each other,
statistics or transforms fit on the rows being predicted, and test-time training on the unlabeled
test rows (add-model's `references/model_patterns.md` → "The `_fit` contract", item 6, which also
gives the reasons and the quieter forms inside the network). Run
`python -P -m tabarena.tools.audit_transduction --model <Method>` in the run venv on the CPU next to
the reviewers: it predicts probe rows alone, in batches of other sizes, next to decoy rows and after a
duplicate of themselves, and a `FAIL` names the kind of cause. A library with a transductive mode is
wrapped in its inductive one; one without an inductive mode stops the run until its authors add one
(autogluon/tabarena#720). A pin bump that claims a fix gets the same tool and the full review again:
LimiX `977c3de` fixed its preprocessing and still failed three probes through paths outside the diff.
On a TabArena-v0.2 run the same rule holds per group: certify's `respects_groups` gate (part of the
fast tier) fails a method whose predictions move with rows of other groups, with later rows under
`past_rows`, with the row order or with the group names (add-model's `references/model_patterns.md`,
item 6, the paragraph on grouped tasks). An entrant whose pipeline hands the model the group key
(`GroupKey`) runs only with a certificate made with that pipeline: `ledger certify <Entrant> --only
respects_groups`, and `ledger status` names the entrants that lack one.

For a checkpoint whose training data is not purely synthetic, or one that replaces a checkpoint
with a `leakage_evidence` entry, run `python -P -m tabarena.tools.audit_contamination --model <Method>`
(autogluon/tabarena#723) before the run: its verdict decides whether the new entry keeps the
leakage warning. The full sweep fits every TabArena dataset in several column orders; on a GPU model,
spread it over a few workers of a small SkyPilot pool built from the run's staged environment (a copy
of the run's pool YAML with its own name and `workers: 4`, one job per shard, the tool's data written
to the bucket first because the workers have no OpenML access), with a watcher that takes the pool
down when the jobs end.

## Step 2: Resolve the run venv and install the model's extra

The jobs import the code checked out **here**, so `PYTHON_PATH` must be a venv whose `tabarena`
resolves into this repo. Several venvs under `~/.venvs/` import sibling checkouts; find the right one:

```bash
for v in ~/.venvs/*/bin/python; do echo -n "$v -> "; $v -c "import tabarena, os; print(os.path.realpath(tabarena.__file__))" 2>&1 | tail -1; done
```

Pick the one printing a path under this repo (if `tmp_scripts/README.md` exists it records the
clone's venv). If none does, ask the maintainer whether to create one
(`uv venv --seed --python 3.12 ~/.venvs/tabarena_<clone>_<DDMMYYYY>` then the two installs below).
Set `PY=<that python>` for every command in this skill.

Then install, from the repo root:

```bash
uv pip install --python "$PY" --prerelease=allow -e "./packages/tabarena[benchmark,<extra>]"   # <extra> = the model's pyproject extra
uv pip install --python "$PY" -e ./packages/tabflow                                           # only if `$PY -c "import tabflow.legacy"` fails
$PY -c "import <the model's library>"                                                          # confirm the extra landed
```

`<extra>` is the `pyproject.toml` extra whose requirement matches `info.py`'s `pip_extra` (usually
the model key, e.g. `tabm`, `mitra_v2`, `nori`; check the file, some differ). If no extra exists,
install the `pip_extra` requirement strings directly with `uv pip install --python "$PY" <req...>`.
Skip the install when the library already imports at the pinned version. Report what was installed.

Take torch from PyPI (its Linux wheel is a CUDA build), not from the PyTorch index. A SkyPilot worker rebuilds the
venv from `setup`'s frozen requirements with `uv pip install --no-deps -r` against PyPI, so a pin with a local label
such as `torch==2.13.0+cu130` resolves on no worker: every worker of `beyondarena_seldon_09112026`'s first pool
FAILED in setup that way. When another CUDA build is needed, pass its index through
`SkyPilotSetup(requirements_extra_lines=...)`, and before applying a pool check that the staged requirements resolve:
`uv pip install --dry-run -r <requirements.txt>` into a throwaway venv (the pool YAML's `ENV_SPEC` names the env
manifest, whose `requirements` entry is the file's URI).

## Step 3: Generate `tmp_scripts/run_<model>.py`

Create `tmp_scripts/` at the repo root if it does not exist (`.gitignore` lists `/tmp_scripts/`).
Copy `references/run_benchmark_template.py` to `tmp_scripts/run_<model key>.py` and fill every
marker: the module docstring notes, `BENCHMARK_NAME`, `PYTHON_PATH`, `MODEL`, `NUM_CONFIGS`,
`SMOKE_EXTRA_HYPERPARAMETERS`, the `ModelJob` resources (GPU: `num_gpus` plus the mandatory
`fake_memory_for_estimates`; any `time_limit`), `task_subset`, the scheduler (the pool name,
`workers`, `secrets` and `bundle_size` in `_scheduler_setup`; the partition for SLURM), and the eval
`subsets`. Remove the guidance comments that do not apply so the result reads like the existing
per-model scripts. Keep it importable and lint-clean (`from __future__ import annotations`, 120
columns, `ruff check --fix` + `ruff format`).

For a CPU model drop the resources dict, set `name="cpu"` and use
`SkyPilotSetup(bundle_size=10, workers=100, use_pool=True, pool_name=...)`, or
`GCPSlurmSetup(cpu_partition="cpun416mtspotinteractive", bundle_size=2)` for SLURM. For a local no-SLURM run
swap `GCPSlurmSetup` for `LocalSequentialSetup(continue_on_error=True)` and `python_path=sys.executable`
(see `packages/tabflow/experiments/legacy/run_tabarena_v0pt1_local.py`).

The `eval` half keeps `figure_file_type=("pdf", "png")` so every figure of every default subset is
written in both formats, and `pareto_focus_new_methods=True` so the new model is box-labeled in all
four Pareto figures even when it is not on the front (the front alone is emphasized otherwise).
After `run_eval` the script prints where the run's methods landed in each subset, in Elo order.

`EvalMethod(MODEL)` labels the run's method with the registry's `display_name` in the leaderboard and
every figure (the label the hosted leaderboard uses, e.g. `Xiaomi-TabLDM`) instead of the raw `TA-...`
config type; `display_name_override` replaces it. A re-run of a model that is already hosted needs a
`result_suffix` (e.g. `" [Rerun]"`), which is appended to the label; without it both carry the same
label and `run_eval` prints a warning.

## Step 4: Smoke-fit the model locally

Run the smoke fit before spending cluster time. It is the body of
`tests/tabarena/models/test_all_models.py` for this one model, minus the GPU skip: a GPU model is
fit on the CPU when this machine has no CUDA device (most login and head nodes do not).

```bash
mkdir -p tmp_scripts/logs
$PY tmp_scripts/run_<model>.py smoke > tmp_scripts/logs/<benchmark_name>_smoke.log 2>&1
```

Run it in the background and wait for exit (tree models take a minute or two; foundation models
fine-tuning on the CPU take several). Success ends with `SMOKE OK`. On failure read the traceback:
an import error means Step 2 missed a dependency; a device error means the wrapper needs
`SMOKE_EXTRA_HYPERPARAMETERS = {"device": "cpu"}` (or genuinely cannot run without a GPU, then say
so and ask whether to skip the smoke fit); anything else is a wrapper bug to fix before launching.
Report the outcome and the wall time. The toy fits write an `AutogluonModels/` folder in the
working directory (gitignored); remove the run's subfolders when done.

When the model has its own tests (`packages/tabarena/src/tabarena/models/<key>/tests/`), run them
too: `$PY -m pytest packages/tabarena/src/tabarena/models/<key>/tests -q`. CI never runs them, so
this is where they catch a wrapper regression before the cluster does.

## Step 5: Set up and launch

`setup` prefetches foundation weights, materializes the tasks, runs the Ray cache check and writes
the job files. It takes minutes; run it in the background and follow the log:

```bash
$PY tmp_scripts/run_<model>.py setup > tmp_scripts/logs/<benchmark_name>_setup.log 2>&1
```

From the log take the `Approved N (experiment, dataset, fold, repeat) items` line, which is the
number of `results.pkl` files the run will add. Also count the results already cached,
`find <WORKSPACE>/output/<benchmark_name>/data -name results.pkl | wc -l`, so the expected total is
`existing + N`.

SkyPilot (`skypilot-pool`, the default, and `skypilot`): `setup` also freezes the run venv, archives
the checkouts it installs and copies the batch plus one task file per bundle into the bucket, then
prints a command block: an endpoint guard, `sky check gcp` (once per machine), then
`sky jobs pool apply -y -p <pool> <pool.yaml>` (the YAML carries `min_workers: 0` and the worker count as
`max_workers`) and `sky jobs launch -y -d --pool <pool> ...` in pool mode, or one
`sky jobs launch -y -d -n <launch_id> --num-jobs N <job.yaml>` in per-job mode.
The block's first line names the launch id, the bucket queue and the bundle count, which Step 6
needs. It ends with the eval reminder and, in pool mode, with `sky jobs pool down -y <pool>`, which
removes the pool when the benchmark is finished. The cluster's admin policy rejects a pool that does not
scale to zero, so the pool starts with no workers, adds them as jobs wait, and stops an idle worker after
`pool_downscale_delay_seconds` (120 by default, at most 600).

### Spot region (SkyPilot)

The cluster's admin policy places a request that names no region: it tries the spot zones of every region
with a subnet, ordered by GCP's estimate of how long a spot VM survives there, and by price only within the
same estimate. The longer-lived zones are often the expensive ones: the iLTM runs of November 2026 landed in
europe-north1 and asia-northeast1 at $2.10 to $2.14 per RTX PRO 6000 hour, while us-east1 and us-west1
cost $1.36. The policy accepts an explicit region that has a subnet, so `SkyPilotSetup(infra=...)` pins the
workers. A tuple renders `any_of` over its regions in order, and the pool's workers land wherever one of
them has capacity. Both forms passed the policy on 2026-11-29 (`sky launch --dryrun` and an empty test pool).
A pool's jobs ask for the hardware only; the pool spec carries the regions.

Pin the cheapest regions (the template's `CHEAP_SPOT_REGIONS`) for jobs of short items, which is most of a
run: every TabArena-v0.1 item (its time limit is 1 h), a CPU sweep, and the BeyondArena tables with up to
100k training rows. A cheap spot region tends to preempt more often, and a preempted worker repeats only
the item it was fitting, so the loss is minutes. Keep the default placement for a job of multi-hour items,
such as the BeyondArena tables above 100k training rows, where a preemption repeats hours of work. Give
that job a pool of its own through its `ModelJob.scheduler` override, since one pool has one placement:

```python
ModelJob(models=(MODEL, NUM_CONFIGS), name="gpu_large", resources=gpu, tasks=TaskSubset(subset=["core2k", "large"]),
         scheduler={"infra": None, "pool_name": f"{POOL_NAME}-l"}),
```

Before the launch, compare the current prices (`sky gpus list RTXPRO6000:1 --infra gcp --all-regions`; for
a CPU shape, `sky launch --dryrun` of a one-line task with that shape prints the chosen region and its
price), update `CHEAP_SPOT_REGIONS` when the cheapest regions changed, and use the pinned regions' price in
the cost estimate. Two regions give the pool more spot capacity than one. When a pinned pool stays below
its worker count for long, add the next-cheapest region (us-central1 in November 2026) rather than
unpinning it. The bucket stays in the EU (`gs://p2or-sky-cache-eu-dev` holds the shared dataset and
weight cache): a US worker pulls its datasets and weights across the Atlantic, about $15 to $20 of
transfer for a 32-worker run, small next to the saving.

SLURM (`--scheduler slurm`): the log prints the `sbatch --array=0-K%N ... <job.json>` command(s)
after `Run the following ... command(s) to launch the jobs`. `K+1` is the array length. Several
commands appear when jobs differ in bundle size or exceed `max_array_size`; each is its own array.

Hand-off mode stops here. Give the maintainer the launch commands, the expected totals, the
monitoring one-liner from Step 6 with `--once`, the log location (`<run_uri>/logs/<launch_id>/` for
SkyPilot, `<WORKSPACE>/slurm_out/<benchmark_name>/<job_id>/` for SLURM), the `eval` command and, for
a pool, the `pool down` command; then offer the `BENCHMARK_LOG.md` entry (Step 8).

End-to-end mode: run the commands exactly as printed. For a pool, launch right after the apply: its
workers only start once jobs wait for them, so `pool status` shows none READY before the launch. Record the
job ids from `sky jobs queue` (with `--all` once a run has more than 50 jobs); for SLURM, record the id
from `Submitted batch job <id>`. Tell the maintainer the ids, the bundle or array counts and the
hardware.

Do not re-apply the pool YAML with a smaller `max_workers:` while items still run on the pool: on this
cluster's fork the apply bumps the pool version and replaces every worker, and a managed job recovered
onto a new worker resumes its claim but restarts the item from scratch with a fresh budget
(`#RECOVERIES` in `sky jobs queue --all` increments, `sky jobs logs <id>` shows `resuming own claim`;
the `beyondarena_tfms_22092026` run lost 11.5 h and 6 h of two TabPFN-3.5 fits that way). Leave the
idle workers until the last item ends, or scale only a pool with nothing running; a changed
environment always needs a fresh pool for the same reason.
The block's first line names the launch id, the bucket queue and the bundle count.
Keep a pool name at 22 characters or fewer (`SkyPilotSetup` rejects longer ones): SkyPilot cuts a longer
worker cluster name on GCP to a 23-character prefix plus a 2-character hash, so the workers of one pool, and
of two pools that share the prefix, collide on the `skypilot-cluster-name` label. The first Kumo-Tabular run
(`tabarena-kumotabular-28092026`, 32 workers) sat at 19 READY for half an hour that way while every VM billed,
and a second pool next to it collided with the first.

## Step 6: Monitor the run (end-to-end mode)

Watch the launch with its progress script through the `Monitor` tool, `persistent: true` (runs
span hours). For SkyPilot, the default:

```bash
.claude/skills/benchmark-model/references/sky_progress.sh <queue_uri> <n_bundles> \
  --launch <launch_id> --pool <pool> --interval 900
```

Both values are on the first line of the printed command block. It counts
the `done/` and `failed/` markers in the bucket queue, lists `sky jobs queue` for the launch, and exits
when every bundle is done or no worker job is left. Failed items are listed with their coordinates;
their logs are at `<run_uri>/logs/<launch_id>/<bundle>_<item>.log` (`gcloud storage cat`). A `setup`
relaunch re-enumerates only the missing items into a fresh queue, exactly like SLURM, but only after
the previous launch has drained (`sky_progress.sh` prints `DONE` or `WORKERS GONE`) or was cancelled:
the cache check sees only synced results, so items still in flight would be enumerated again and
fitted twice. `setup` warns about such a launch (in its log and in the printed command block); do not
launch over it. Editing the checkout or the venv while a launch runs is safe, the workers use the
environment and batch staged in the bucket.

For SLURM, one monitor per array:

```bash
.claude/skills/benchmark-model/references/slurm_progress.sh <job_id> <K+1> \
  --results-dir <WORKSPACE>/output/<benchmark_name>/data --expected-results <existing + N> \
  --log-dir <WORKSPACE>/slurm_out/<benchmark_name>/<job_id> --interval 900
```

Every interval it prints one line: the percentage of array tasks left, the done / failed / running
/ queued / requeued counts, and the `results.pkl` count against the expected total. Each newly
failed task is listed once with its state, exit code and log file. It exits with `DONE ...` when
`squeue` lists nothing for the job (exit code 2 when at least one task failed). Use `--once` for an
on-demand snapshot when the maintainer asks.

Relay each progress line to the maintainer briefly (one sentence with the percentage left and the
counts). Fifteen minutes is the default interval; use 5 minutes for `lite` trials and 30 for
multi-day CPU sweeps. A run that shows no progress across three intervals while tasks are running
deserves a look at a running task's log before reporting it.

When a task fails, read the tail of its `.out` file (`grep -nE "Traceback|Error|out of memory|Killed|TIME LIMIT" <log>`)
and classify:

| Symptom | Meaning | Action |
|---|---|---|
| `NODE_FAIL`, `PREEMPTED`, `REQUEUED` | spot node lost; the submit script sets `--requeue` | nothing, the task re-runs by itself |
| `TIMEOUT` | the fit exceeded `time_limit_per_config x configs_per_job + overhead` | check whether the dataset is a known long tail; a `time_limit` bump or a smaller `bundle_size` for that dataset, then relaunch |
| CUDA out of memory | folds co-scheduled on the card, or one huge table | confirm `fake_memory_for_estimates`; for a single wide table consider `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the wrapper's warm-up, a smaller support size, or `fold_fitting_strategy="sequential_local"` |
| Python traceback in the wrapper | a bug the smoke fit did not reach | fix it in the wrapper, then relaunch |
| `jq: command not found`, import errors | environment, not the model | fix the venv, then relaunch |
| every pool worker `FAILED` minutes after `pool apply`, the controller log (`sky jobs pool logs --controller --no-follow --tail 2000 <pool>`) showing `No solution found when resolving dependencies` for a `+cu...` torch pin | the run venv's torch came from the PyTorch index and its local version label is not on PyPI (Step 2) | `pool down`, reinstall PyPI's torch of the same version in the run venv, run `setup` again (a new env manifest) and dry-run the staged requirements before the next `pool apply` |
| `PENDING` with reason `launch failed requeued held` | the spot node failed to boot; SLURM requeued the task but holds it until someone releases it | `scontrol release <job>_<task>`; a loop over `squeue -r -o "%i %r"` every few minutes when the partition keeps losing nodes |
| `LocalEntryNotFoundError`, `PretrainedWeightsUnavailableError`, `WeightsUnavailableError` | the job ran with `offline_weights` and a checkpoint was not in the shared cache | re-run `setup` (its head-node prefetch fills the cache) or set `offline_weights=False` on the plan for that run |
| `##### item FAILED` lines with `##### bundle summary: ok=N failed=M` | one item of the bundle failed; the array task continues with its siblings and exits non-zero at the end | count the `results.pkl` files, not the task state: a `FAILED` task may have completed most of its items, and only the failed ones are missing |
| a pool stuck below its size with workers in `STARTING` after their setup log ends `SUCCEEDED`, the controller log (`sky jobs pool logs --controller --no-follow --tail 300 <pool>`) repeating `Found 2 node(s) with the same cluster name tag`, `sky_progress.sh --pool <pool>` printing `DUPLICATE VM` | two workers share one GCP cluster name because the pool name is too long (Step 5); the prober fails on every pass and promotes no worker | do not delete one of the VMs, it may belong to the other worker; cancel the launch's worker jobs, take the pool down, re-run `setup` with a pool name of at most 22 characters and launch again (finished items stay cached) |
| a tabflow worker job ending with exit code 4 and `already runs on this machine` in `sky jobs logs <id>`; before the guard, two heartbeat owners with the same `host` name and boot id at once | two managed jobs of one launch got the same cluster on GCP: SkyPilot cuts `<launch name>-<job id>` to 35 characters and a 2-character hash, so a launch name longer than 17 characters loses the job id (the same cause as the pool row above). The second worker shares the first one's memory, so an out-of-memory failure next to it is no evidence against the method. The second worker takes no items, waits until the first has ended, and ends | nothing for the job itself. Keep tabflow's default launch names (`tf-MMDD-HHMMSS`; `Launch` refuses a longer SkyPilot name), and rerun an out-of-memory failure that ran next to another worker before changing the method |
| an item running far past a finished sibling's time, `#RECOVERIES > 0` for its job in `sky jobs queue --all`, `resuming own claim` in `sky jobs logs <id>` | the worker was replaced (a spot preemption, or a pool re-apply, see Step 5) and the item restarted from scratch; not a stall | nothing, apart from noting the restart in the log entry; compare the fit times of finished siblings before calling an item stuck |
| `OSError: [Errno 28] No space left on device` in `save_child` / `save_pkl`, or a Ray `OutOfMemoryError` with one runner holding most of the node's RAM, on small tables too | the fitted model saves far larger than its cache: on an AutoGluon that pickled tensors, slices of one batched tensor each wrote the whole storage (FTFM, ftfm_21102026: 8x, 34 GB for a 22k-row table); with `model_tensors.pt`, a slice that keeps a much larger tensor alive. AutoGluon saves and sizes the model, so disk and RAM fill together | cancel the launch; on one VM, run a failed item and sample `df`, the item scratch (`du`) and the runner's RSS; compare the refit model's `model.pkl` and `model_tensors.pt` with the expected cache size (`python -P -m tabarena.tools.audit_pickle --model <Method>` in the run venv). Fix in the wrapper (copy such a slice into its own storage after `fit`, see add-model's "Context caches: only in the refit model"), rerun the failed tables on that VM, then relaunch the full run under a new `benchmark_name` |
| `(raylet) Task run_bash_command_with_log_and_return_pid failed due to oom. There are infinite oom retries remaining` in `sky jobs logs <id>`, the node near 95% of its RAM, only on the largest tables, the item restarting from scratch every few minutes | the wrapper keeps a fitted state that grows with the training rows (a context or KV cache) inside `model.pkl`, and AutoGluon's pickled-size estimate and save copy it (Seldon on GiveMeSomeCredit, #701) | cancel the launch: the retries never end. Confirm with `python -P -m tabarena.tools.audit_pickle --model <Method>` in the run venv, make the state reach AutoGluon's `model_tensors.pt` (an AutoGluon that writes it, the state held as torch tensors), and rerun every item of the model, not only the failed ones: the copy also inflated the training time of every item that passed |
| `TimeLimitExceeded` from `_get_fold_time_limit` after thousands of `CUDACachingAllocator ... memory allocation failed` or `auto batch skip` lines, one to three children fitted in hours | a library that survives GPU out-of-memory by shrinking its batches and crawls until AutoGluon projects the remaining folds past the limit: a memory failure that never raises | treat it as out-of-memory and cap the in-context table in the wrapper. Measure rows and columns separately before choosing the cap: LimiX-2 passed 38k x 318 in 4 h but not 53.6k x 243 or 7.9k x 1652 (the same 13M cells), so a rows x columns budget is the wrong proxy; prefer the library's own knobs (`test_batch_size`, `max_num_rows`), engage the cap only above a shape that fails, and rerun every affected table with the final code |

A `FAILED` array task is a bundle with at least one failed item. The log carries one `##### item
FAILED (exit N)` line per failed item and a final `##### bundle summary` line; three consecutive
failures stop the bundle early. Read the traceback of the first failed item, not the last lines of
the file. Predictor artifacts of a job live under `$TABARENA_MODEL_ARTIFACTS_BASE_PATH`
(node-local scratch, removed with the job), so nothing of a failed fit survives on the node; the Ray
worker logs of a failed item are copied to `slurm_out/<benchmark>/<ARRAY_JOB_ID>/ray_logs/task_<i>/`.
Every `results.pkl` records `experiment_metadata["warmup_report"]` and `["timing_audit"]`;
`python -P -m tabarena.tools.audit_warmup --results <WORKSPACE>/output/<benchmark_name>/data`
summarizes them after the run (warm-up failures, packages imported inside the timed sections).

**Failed items are fixed and run again. They are never signed off to get a leaderboard.** A
leaderboard with imputed cells for the new model is not a result to report: it is a list of items
that still have to run. This holds for test and smoke runs without exception (no method is imputed
there), and for a real run until the maintainer decides otherwise for a named item. The first
smoke run of TabArena-v0.2 is the example of what not to do: 39 failed items were closed in the
triage as `unfixable` by Claude, and two foundation models stood on top of a leaderboard with a third of
their cells imputed. Every one of those failures had a fix:

A fix belongs to the method, not to the run. It goes into the model's wrapper, its config or the settings
its class states (`pipeline_elements`, a `MethodSettings` limit), is frozen as a version of the method
(`python -P -m tabarena.method.history freeze <Method> --note ...`, with `--code-change` for a wrapper fix),
recertified, and the items rerun from the triage (`status: fixed_in_version_N`, `rerun: affected`). A cap
that the plan sets for single items (a study element or a limit on the failed items only) is no fix: the
result would describe how the run was set up and not what the method is, and the next run of the method
fails the same way. On a timeout or out of memory, reduce the compute so the model still gives its best,
and take the least reduction that fits, measured on the failed shape.

### Fallback steps

Every item first runs the model as it is, on all its rows and columns. A reduction is a fallback step the
model class states (`fallbacks`, a tuple of config changes, least reduction first): an attempt that failed
on memory or time (`RESOURCE_CAUSES`) runs again at the next step, by itself in the workers and in a triage
rerun, and its record states the step (`item.fallback`). A step engages only above a shape (a column cap, a
cell cap, a context size), so it leaves every table below that shape as it was.

A run of a method that ran before (a rerun, a study on the same datasets, a tuning run, a new version) starts
each dataset at the step its earlier run needed there: `tabflow plan --arena ... --results <result store>` reads
the governing records and carries the step by what it does, so a version whose ladder changed lands on the same
reduction or refuses until a person picks the start. A plan with nothing to read says why with `--no-results`.
Ask the maintainer before starting a dataset lower than its carried step (the version is faster) and pass the
answer as `--start-step METHOD:DATASET:STEP --start-reason "<why>"`. The batch keeps each carried or picked step
with its evidence (`WorkBatch.fallbacks`), and `tabflow plan` prints them; report them with the launch.

The steps write down what a practitioner does by hand when a model does not fit a table: try the same model
with less and less compute until it fits, and change as little as possible on the way. A model that fits every
table needs no steps, and a model with many steps is one that is hard to run, which is worth knowing. The
benchmark states the steps once per model, instead of letting each run improvise, for three reasons: every
dataset gets the same ladder (so a step is a property of the model and not of the datasets that failed), the
record shows how far down a result went, and the next run of the model takes the same path. Write the steps
with `ladder(...)` from `tabarena.models._fallbacks`, one argument per step stating only what it adds to the
step before (`ladder(SEQUENTIAL_FOLDS, {CAPS: {"max_depth": 7}}, row_cap(250_000, 500_000_000))`), and put
the measurement behind each step in the comment above `fallbacks`. A model whose later step drops a reduction
of an earlier one (Kumo-Tabular fits without its KV cache first, then with a smaller cached context) states
its steps whole.

Order the steps so every config keeps as much of the data as it can, from the least reduction to the most:

1. Fix the memory estimate, not the folds. AutoGluon's parallel fold strategy fits as many folds at once as
   the estimates of the model and the data leave room for in host memory (and in GPU memory, for a model that
   estimates it), down to one at a time. An item that runs out of memory with folds in parallel therefore means
   the estimate is too low: fix it in the wrapper (`_estimate_memory_usage`, `estimate_gpu_memory_usage`),
   measured against the record's peak memory. A GPU model without a GPU estimate gets every fold on one card,
   so give it `_estimate_gpu_memory_usage_static` (AutoGluon's own where AutoGluon has the model, as TabM and
   RealMLP reuse it). The run sets `ag.max_gpu_memory_usage_ratio = None` for every model, so the estimate only
   spreads the folds and never skips a fit: a real out-of-memory error goes to the fallback steps.
   Fitting the folds one after the other (`SEQUENTIAL_FOLDS`, the
   config key `set.parallel_folds: False`) is a last resort for a new model: add it as a step only when the
   estimate cannot be made right (the library's memory depends on something AutoGluon does not see, a bug in
   the library, or a wrapper that overrides the fold strategy), and say which in the comment. The models of the
   first trial of TabArena-v0.2 carry it as their first step from before this rule; their estimates get fixed
   when one of them fails again.
2. Cap the hyperparameters that make a config expensive (`CapsMixin`, the config keys `caps` and `floors`):
   `{"caps": {"max_depth": 7}}` lowers a depth above 7 to 7 and leaves a smaller one as it is, `floors` raises
   a value below the bound. A config that leaves the hyperparameter out is compared against the library's
   default (`cap_defaults`, or `_cap_default` where it depends on the task). A string value is left alone
   unless the class reads it as a number (`_cap_value`: EBM reads `interactions="3x"` as 3 pairs per feature).
   Configs that ran within the limits keep their values, so the step changes only the expensive configs and
   every config still fits on all rows.
3. Cap the columns (`MAX_COLS`, AutoGluon's `ag.keep_top_features`), engaged only on tables wider than the cap.
4. Subsample the rows (`row_cap(max_rows, max_cells)`), the last step. A table too large for the host at any
   setting (numerai_v5_2_1m, 1M rows x 2,377 columns) is subsampled; the method has to become more efficient
   to fit it whole. Data Foundry's draw for the row budget stays the first reduction either way. A model that
   subsamples per estimator itself (Kumo-Tabular draws a context per member) keeps its own subsampling in its
   steps, with a smaller fixed size per step, since members that read different rows use more of the data. A
   model that fits a context per fit (Causilo) takes `SUBSAMPLE_CELLS`, AutoGluon's `ag.subsample_cells`, drawn
   in each fold's fit (whole groups when the bag has them, else each class's share). Every other model gets
   `row_cap`, one sample before the inner folds that keeps whole groups and the newest rows of a temporal task.

A cap is a fallback step only, never a change to the search space or to the first attempt: it engages after
an attempt failed, and the failed configs show which hyperparameter to cap. Take the cap from a quick
estimate, not an exhaustive sweep: napkin math on what grows with the hyperparameter (the histograms of
XGBoost grow with the nodes of a level, the split search of a forest with the features a split looks at) or
a proxy fit on a synthetic table of the failed shape, and write the estimate in the comment above
`fallbacks`. In the first trial of TabArena-v0.2 XGBoost caps `max_depth` at 7 (a proxy of 300,000 x 400 rows
took 1.1 GB above the data at depth 10 and none at depth 7), RandomForest caps `max_features` at 0.5 and
ExtraTrees at 0.25 (the configs past the time limit looked at 0.88 to 0.95 and 0.5 to 0.75 of the features),
and EBM caps `interactions` at 500 pairs (its fold models held 42.8 GB at about 3,900 pairs and 20 classes).
A failure after the fit, while the fitted models are held, needs a cap on what the model keeps, not on the data.

How a run takes the steps. Every item runs until it passes; the leaderboard's config states this as
`run_until_pass = True`, and the policy lives here, not in the config:

- An attempt that runs out of memory or time runs again at the model's next step while the model has one
  (`tabflow.worker.falls_back`); the steps do not count against the attempts.
- A failure the method had no part in (`infra`, `preempted`) runs again up to `MAX_ATTEMPTS` (3) attempts in
  all (`tabflow work --max-attempts`).
- Anything else, and a failure past the last step, goes to triage (`tabflow triage`): fix it as a new step or
  a wrapper fix, which is a new method version, and run the item again (`tabflow rerun`). A test run ends
  with no imputed cell.
- A step that changes only parallelism (`SEQUENTIAL_FOLDS`) does not make a fit faster, and the workers do not
  skip it after a timeout. A triage rerun of a timeout can start at the next step that reduces compute; a
  model that times out gets no such step as its next one.

A limit is one rule for every dataset, never a change for the datasets that failed. Before the rerun of a
new step is planned, list the items that passed without it and lie above the shape where the step engages
(the shapes of the failed and the passed items, against the step's caps). Each such item either runs again
with the step, or the step is made general enough that it does not change them, and the maintainer decides
which, case by case. Report that list with the fix; leave the decision to the maintainer.
Which reduction suits which failure:

- out of memory at predict: predict the test rows in batches, or fix the wrapper's own batch estimate.
  Neither touches the train rows, so the model is unchanged; prefer it to a subsample.
- out of memory or time in fit on many rows: subsample the rows (the model's own cap as a fallback step, or
  the benchmark's sampler below), engaged only above the shape that failed. A fallback step sets the sampler
  with `row_cap(max_rows, max_cells)` from `tabarena.models._fallbacks` (its `pipe.sampler` key).
- out of memory on many columns: a column cap in that model only (`MAX_COLS` from the same module is
  AutoGluon's `ag.keep_top_features`, which keeps the columns of highest F-score on the fit's train rows). No model states `max_features` (or
  `max_cells`) unless it failed without one. A limit only skips tasks, and the limits taken over from
  stock AutoGluon or from earlier declarations were not measured for this benchmark.
- a crash on a dtype (`pandas.NA` in scikit-learn, `uint32` in torch): a general rule in the feature steps
  (`Types` hands numeric columns on in NumPy dtypes), never a cast for one dataset.

| Failure | Fix |
|---|---|
| killed at the time limit on the large tasks | the model stops early enough inside its budget, or it subsamples with the benchmark's sampler (`StratifiedSubsample` as the method's `sampler`, which a model class states in `pipeline_elements`, with `above_classes` when only the tasks with many classes are too large; a smoke run subsamples every task) |
| out of GPU or host memory | less memory per fit (folds in sequence, a smaller batch or context) or the sampler above. A really large task runs on the larger card for every method: the plan puts the tasks above its size bound on the large machine tier before the run (`BudgetPolicy.large_above_cells`, R-FAIL-7), never around the items that failed, and `tabflow launch --machine large --gpus 1 --accelerator RTXPRO6000` starts the workers for them |
| out of host memory on a task whose data is small (`oom_host`, the record ending with what the item's processes held) | reproduce it on a node of the run's machine type and image, never only on the login node. The heap of a process can grow while the method uses little, and whether it does depends on the allocator of the image (glibc 2.35 on the run machines of the pilot, a newer one on the login node). `mallinfo2` read inside the process tells the memory in use from the free heap. The pilot's case (`pilot9-20261209`): AutoGluon's fastai model kept one small tensor per training batch, each fold process grew to 15 GB in ten minutes on the run machines and stayed flat in four local runs, and the fix was in the model |
| a crash outside the method (Ray, the node, a network read) | `tabflow rerun --store <run> --cause exception --reason ... --by ...`, then workers for it |
| an item that lost its machine at the same point of its fit in several attempts (`preempted` or `infra`; the triage entry's `lost_at` shows fit times close to each other on different machines) | check whether running out of host memory explains it before an attempt takes a fallback step; the run records such losses as lost machines and leaves the call to triage. Two checks: (1) `sky jobs logs --controller <id>`: "health probe failed" on a VM that was still up is a frozen machine, a preempted or STOPPED cluster is a real preemption; (2) an estimate of the memory: the peak in the last heartbeat, the peaks of the item's other splits and of its dataset on the same machine tier, and what the step it ran holds (bag folds fitted in parallel hold a copy of the data each). When the estimate comes near the machine's memory, decide the entry as `too_much_memory` with that evidence and plan the item at its next fallback step by hand (a batch with `fallback` one higher, as a recorded `oom_host` would get). When it does not, it is a preemption: the row below. Never move a frozen item to an on-demand machine: it freezes there too. `alfa_battle_2_0_task_2` with Linear (trial1-20261214) lost six machines at 350 to 470 s with 48 GB in the last heartbeat; the controller log said health probe failed, and another split of the dataset passed once in two attempts at a 48 GB peak |
| an item that lost its preemptible machine in every attempt (`preempted`), at different points of its fit | `tabflow rerun --store <run> --cause preempted --reason ... --by ...`, then `tabflow launch --on-demand --all-items`: a machine that is not preempted takes the item whether it was planned for a preemptible machine or not (on its machine tier, `--machine`). A plan keeps long items off preemptible machines from the start (`tabflow plan --on-demand-above-s`) |
| an output that cannot be scored (an overflow after the inverse of a target transform) | a general rule in the pipeline, then a rerun; never a special case for one dataset. The overflow became R-SCORE-8: value predictions are held to a range around the train targets on every task whose target ships transformed |

`unfixable` in a triage worklist is the maintainer's decision, made after these were tried, and
Claude does not make it on their behalf. Report failed items and imputed cells as open work, with
the fix you propose for each.

Relaunching is cheap and cache-aware: re-run `setup` (Step 5) after the fix; the cache check
re-approves only the items still missing, and you launch the new, smaller launch (the same pool
while its environment is unchanged, or the new `sbatch` command) and monitor it the same way. Stop the loop and ask the maintainer when a failure needs a design decision
(for example a dataset that cannot fit the card) or when more than a handful of items fail for
the same reason; the Mitra-v2 `hiva_agnostic` case is the reference for such a decision.

Keep one array per benchmark run. When the plan changes while an array runs (a dataset group moves
to another scheduler, the bundle size or time limit changes, a fix needs a relaunch), cancel the
running array first and run `setup` once more so a single new array holds everything still
missing. Do not submit a second array next to a running one: the two overlap unless the datasets
were split by hand, three arrays need three sets of monitors and requeue loops, and a second
`setup` under the same `ModelJob` name overwrites the `slurm_run_data_<benchmark>_<name>.json`
that the running tasks read when they start, so they would run the wrong items. Cancelling is
cheap: every finished item already has its `results.pkl`, so only the item each task is on is lost,
and the cache check folds the rest into the new array. The same rule holds for SkyPilot launches:
let a launch drain or cancel it before the next `setup`.

The run is complete when every array is `DONE` and the `results.pkl` count equals the expected
total. State both numbers.

## Step 7: Evaluate and report

Run the eval in the background and wait for it (post-processing plus four subsets in two figure
formats takes a while):

```bash
$PY tmp_scripts/run_<model>.py eval > tmp_scripts/logs/<benchmark_name>_eval.log 2>&1
```

Pass the same `--scheduler` as the launch: for SkyPilot the eval first mirrors the bucket's
`output/data` into `<WORKSPACE>/output/<benchmark_name>/data` (nothing local is deleted, so SLURM and
SkyPilot results of one `benchmark_name` merge), then proceeds as usual.

Outputs land in `tmp_scripts/eval_output/<benchmark_name>/`: `leaderboards/<subset>.csv` and, per
subset under `subsets/<subset>/`, `tabarena_leaderboard.csv`, `results_per_split.csv` (one row per dataset,
split and method), the `tuning-impact-elo*` bar plots,
`winrate_matrix.*` plus `winrate_explorer.html`, the four `pareto_front_*` figures (Elo and
improvability against train and inference time; the new model carries a boxed label in each) and the
two `pareto_front_explorer*.html` pages. The log ends with `Position of this run's methods`.

A TabArena-v0.2 run is evaluated from a result store: `tabarena.store.pack` per method, `upload` into
R2 or into a folder (`folder_bucket`), then `TabArenaV0pt2Context.evaluate`. The tuned and ensembled
entries of a method with more than one config score against the reference file of each split (its
labels and role columns), so the store has to hold them. `upload` writes the ones of the splits it
uploads, and the evaluation stops before it computes anything when one is missing, naming the first.
For results uploaded with `references=False`, write them with
`tabarena.store.write_references(<release>, <folder>)` into the folder store first.

Report to the maintainer, in this order:

1. Where the new model landed: one line per subset from the position block (position out of N,
   Elo with its interval, imputed share if any).
2. The full-subset leaderboard as a markdown table (the `format_leaderboard` columns the log
   prints: method, Elo, CI, normalized score, rank, improvability, train and inference time per 1K),
   cut to the top ten plus every row of the new model, with the new model's rows in bold. Add a line
   naming the neighbors it displaced or sits between.
3. The figure paths, PNG first, with the Pareto figures called out.
4. Anything the numbers hide: imputed tasks, failed splits that were left out, time-limit hits,
   the `flash-attn` kind of "installed without X" caveat.
5. The link to the results artifact (below).

The report goes to the chat. Never comment on the PR or edit its description on your own initiative,
not even for the stage-2 results comment the PR template describes: draft the text, show it to the
maintainer, and post it only after they say so. Posted text starts with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`
as its first line unless the maintainer says otherwise.

### Results artifact

After the report, publish a Claude artifact (the Artifact tool) without being asked. It is the
maintainer's own view of the run, and for a run tied to a PR also where the maintainer signs off on the results
comment before anything goes to GitHub (below). Its minimum is
the figures of each arena the model ran on, usually the Pareto front of Elo against inference
time for each arena the model ran on, on the subset that represents it (the classification subset for a
classification-only model). Beyond that, shape the page to what this run shows; the pattern below has
worked well, take from it what fits:

- A header naming the model and the run, with a row of facts: benchmark name, PR head, items or
  splits times configs, imputed share, hardware.
- A "where it lands" table: position and Elo with its interval per subset, one column per variant
  (default, tuned, tuned + ensemble) when the model has a search space, with a "Copy as Markdown"
  button, plus a line on the fit and inference times against the closest baselines.
- A subset switcher (all tasks, binary, multiclass, regression, or the subsets the model ran on) above
  a grid of that subset's figures: the four Pareto fronts (Elo and improvability against train and
  inference time), and for a tuned model the tuning-impact plot and the win-rate matrix as full-width
  figures (a wide one scrolls sideways inside its frame).
- For each figure a title, a one-line caption on how to read it, a "Copy image" button and an
  "Open full size" link.

Publish the PNGs as the artifact's own files (for example `figs/<subset>/<figure>.png`) and keep them on
a white plate in both themes, since they are drawn on white. The copy button uses
`navigator.clipboard.write` with a `ClipboardItem` inside the click handler and falls back to a
"right-click, Copy image" hint, because some views block image copying. Keep PR comment and
description text out of the page.

Write ranks as `13 / 120` (or "rank 13 of 120"), never `#13/120`, in everything meant to be pasted into
GitHub: the "Copy as Markdown" output, figure captions and the PR comment drafts. GitHub links `#<digits>`
to the issue or PR of that number, and a backslash, `&#35;` or an HTML comment between the `#` and the
digits does not stop it (checked with GitHub's Markdown API); only a code span does. Have the copy
function drop a `#` before a digit as a guard.

### PR results comment and the assets branch

For a run tied to a PR, draft the results comment after the report, without being asked, so the maintainer
does not write it. The order is fixed: the maintainer reads the draft in the results artifact, signs off, and
only then does anything go to GitHub. Claude then publishes the figures and posts the comment.

GitHub has no API for the image uploads its comment editor makes, so the comment's figures live on the
maintainer's public fork: [`references/publish_pr_assets.py`](references/publish_pr_assets.py) pushes them to
the branch `pr-assets` (folder `runs/<benchmark_name>/`) and prints commit-pinned `raw.githubusercontent.com`
`<img>` lines. The branch is never merged anywhere. It is public, and a commit pushed to it stays reachable by
its SHA after a later push or a force-push, so treat every push as permanent. The script splits the files:

- Public: the picked figures (PNG) and every slice's `tabarena_leaderboard.csv`, nothing else. It scans the
  text files and stops on a bucket or storage URI, a home path, an email address, an IP address, a host-only
  URL such as the SkyPilot API server, the value of a secret-like environment variable, and any leaderboard
  method that `--public-method` (the PR's model) and `--public-roster <arena>` (the roster on `origin/main`)
  do not cover. The last check matters when the context compares against a method that is not public yet.
  `--public-roster` imports main's roster module with `--python` (the run venv), because its entries come
  from each model's `info.py` and their leaderboard names (`model_key`, `config_type`) are computed, not
  written in `methods.py`.
- Private: logs, the launch script, the log entry and the drafts go with `--log` / `--note` to `--backup-uri`,
  a `gs://` prefix in the sky-cache bucket the run used, under
  `<user>/tabarena/run_records/<benchmark_name>/` (not the run's `runs/` prefix, which upload-method's
  cleanup deletes). The script refuses `--log` and `--note` without a `gs://` URI. Logs never go to GitHub:
  they name buckets, hosts, user names and paths, and the scan cannot vouch for free text.

1. Pick the slices before the figures. Always the arena's main slice (`core2k`, or all TabArena tasks) and
   the problem types the model supports. Then up to three context slices, from the position block:
   - where the best variant ranks five or more places better or worse than on the main slice, and
   - any slice tied to something that happened in the run: the large tables after memory or time-limit
     trouble, the slice a fix targeted, the slice with imputed tasks.

   A slice the model leads or trails on is the one the authors and reviewers ask about first (iLTM, #687:
   rank 14 of 46 overall, rank 2 of 40 on the large tables, which the comment shows next to the overall
   figures).
2. Figures, as `--figure <slice>:<name>`: for the main slice `tuning-impact-elo` (a model with a search
   space; else the Pareto front of Elo against inference time) and `pareto_front_elo_vs_time_train`; for each
   context slice the same pair; behind the fold `pareto_front_elo_vs_time_infer`, `winrate_matrix` and
   `result_plots:per_model_elo`.
3. Write the comment from [`references/pr_results_comment_template.md`](references/pr_results_comment_template.md)
   into `tmp_scripts/pr<n>/results_comment.md`: the finding in two or three sentences, the slice table (one
   column per variant), one line on time per 1K rows against the neighbors, the main and context figures two
   per row, the rest folded, then the run (configs, protocol, versions, failures and fixes with links,
   hardware, wall time) and where the results are hosted, with the folder link. Ranks as "rank 14 of 46",
   never `#14`. Every number comes from the eval log or the run record. Leave the image URLs as
   `<raw>/figures/<slice>/<name>.png` placeholders until step 6.
4. Dry-run the script (no `--push`) with the figures, `--public-method`, `--public-roster`, `--backup-uri`
   and the logs and notes, and fix whatever it refuses:

   ```bash
   python3 .claude/skills/benchmark-model/references/publish_pr_assets.py \
       --benchmark-name <benchmark_name> --eval-dir tmp_scripts/eval_output/<benchmark_name> \
       --title "<Model> on <arena> (PR <n>)" --figure <slice>:<figure> ... \
       --public-method <leaderboard name of the PR's model> --public-roster <arena> --python "$PY" \
       --backup-uri gs://<sky-cache bucket>/<user>/tabarena/run_records/<benchmark_name> \
       --log tmp_scripts/logs/<benchmark_name>_eval.log --log <setup and progress logs> \
       --log <the inspect and upload logs, after upload-method> --log tmp_scripts/run_<model>.py \
       --note <the BENCHMARK_LOG entry> --note tmp_scripts/pr<n>/results_comment.md
   ```
5. Put the draft into the results artifact (below) as a section of its own: the comment rendered with the
   local figures, the dry run's public file list and leaderboard methods, and the private backup URI. Ask the
   maintainer to sign off on it there.
6. After the sign-off, run the same command with `--push`, fill the printed raw URL into the comment's
   placeholders and the folder link, check one image URL returns 200, and post with
   `gh pr comment <n> -R autogluon/tabarena --body-file tmp_scripts/pr<n>/results_comment.md`. A change the
   maintainer asks for after the push needs no new push unless a figure changes.

`upload-method`'s cleanup deletes the run's logs and setup files with the rest; run the private backup (a
`--push`, or `gcloud storage cp` of the logs alone when the comment is not signed off yet) before it.

### CPU models: check the fit times before they replace hosted results

A re-run of a CPU model reproduces its Elo but not necessarily its fit times: CatBoost and EBM re-run on
`n4-standard-16` spot nodes in September 2026 matched the July suite's Elo exactly while their median fit
time per 1K rows came out 1.5 to 1.6 times higher, and the results were not hosted for that reason. Before a
CPU rerun takes over a collection slot, compare its `median_time_train_s_per_1K` with the suite it replaces
and explain any gap. The open questions to settle, with tests rather than assumptions: whether the tree
boosters should be timed with the physical cores only (the 16 vCPUs of an `n4-standard-16` are 8 physical
cores with hyper-threads; `num_cpus=None` resolves to all 16) or with every vCPU, whether their thread
count should follow that choice, and which machine and CPU count the hosted suite was timed on (record
both in the log entry of every CPU run). The same run type on GPU nodes is unaffected: the foundation
models re-run under the new pipeline got faster, as the pipeline change predicts.

## Step 8: Record the run and hand over

Append the run to `packages/tabflow/BENCHMARK_LOG.md` (newest first, template at the top of
that file): model and config count, the git SHA the jobs ran on, the validation protocol key the
context enforced (`8x1` for TabArena), the purpose, the notes (partition or SkyPilot infra,
accelerator, workers and pool name, the env manifest hash and repo shas from `launch.json`,
bundle size, VRAM setting, wall time, failures and their fixes, extra deps, the venv), and the
verbatim `setup()` plan as run. The log is committed even though the script is not. In hand-off mode
offer the entry; in end-to-end mode write it.

Next in the lifecycle is the `upload-method` skill, pointed at `<WORKSPACE>/output/<benchmark_name>/data`.

### TabArena-v0.2

A v0.2 run starts from the ledger and has no `run_<model>.py`. Its entrant and its run are entries of
`arena/ledger.py`, `python -P -m tabarena.contexts.tabarena_v0pt2.ledger plan <run> --store <run store> --results
<result store>` prints the plan command, and it runs on `core`, the splits of the leaderboard, or on `lite` as a pilot.
State the estimated cost next to the recommendation in `config.updates` and wait for the maintainer's yes (R-UPDATE-7).
When the results are complete, `ledger compare <entrant> --store <folder>` is the evidence. The whole path, and the one
for rerunning models with a better pipeline step, is in the `knowledge-tabarena` skill under "Procedures".

## Systems and hosted APIs

A system (`packages/tabarena/src/tabarena/systems/<key>/`) runs through the same plan with four
differences. The job entry is its generator, `ModelJob(models=(gen_<key>, 0))`, which runs every
manual config (`<Name>_c1_default`, `_c2_default`, ...) and has no search space. The bundle carries
`system_experiments=True`. The plan sets `prefetch_model_weights=False`. There is no registry smoke
fit: `smoke` runs the system through the official pipeline on the first split of three small tasks.
`EvalMethod("<System>")` resolves through the system registry; with several configs give each its
own `EvalMethod(ag_name_override=f"{name}_c{i}", display_name_override=...)` so each is labelled, and
remember for `upload-method` that every config is hosted as its own `MethodMetadata` (see
`systems/autogluon/info.py`). Local systems (AutoGluon, TabFM+) otherwise follow Steps 2 to 8 with
the model template.

A hosted API (`tags=("closed-source-api",)`) uses
[`references/run_api_system_template.py`](references/run_api_system_template.py) (`audit`, `smoke`,
`setup`, `eval`) and these steps instead of Steps 4 to 6. The API gets the training table and the
test features, and every TabArena dataset is public, so nothing is launched before the client has
been read and the API probed.

A pre-launch run (README, "Submission process") benchmarks a method before its public launch: an API version
already served in production but not announced, or a model whose release the pull request will pin. It follows the
same steps, with five differences. Before the run starts, the provider names a launch date no more than two weeks
after the run; we do not hold results for a paper decision or another event that may come later, and a launch that
slips past the two weeks drops the run (the method can come back through the usual process once it is public). The
evaluation is fixed when the run starts (configs, time limit, client or
package version, the provider's settings), and a change the provider asks for afterwards is a new submission rather
than a rerun of the same one. The run, its results and the eval stay private: no pull request, issue, PR comment,
artifact or commit that names the version before the launch date the provider gave. Record what the run used (the
server version in each result's `api_server_info`, the client pin, or the package version and checkpoint hash) in
the run's notes. On the launch date, check that the launched version is the one that ran before anything is opened
or uploaded; if it differs, nothing is published and the run is repeated on the launched version.

1. Read the client. Read `system.py` for what leaves the process and how: endpoint, key handling,
   payload, retries, timeouts, which fit inputs it forwards. Then run `audit --offline`: the
   static scan plus the first request the client tries, with the network blocked, so no key is
   needed and nothing is sent (the template sets a placeholder key for wrappers that read it before
   building the request). Report the request outline to the maintainer: hosts, JSON keys, table
   shapes and columns. A task identifier (dataset name, task id, fold), a target column outside the
   training table, or a host other than the provider's endpoint stops the run.
2. Ask for what only the maintainer knows, in one `AskUserQuestion` when it is not in the context:
   whether the evaluation key is available, and the concurrency the provider allows (`NUM_WORKERS`).
   The key lives in an environment variable in the maintainer's shell. Never write it into a script,
   a file in the repo, the job JSON, a log entry or a PR. Without the key, stop after the offline
   audit and `setup` and say what is pending.
3. With the key, run `audit` (the live probes: transduction, relabeled and shuffled labels, feature
   jitter against a local reference on the test rows without a training copy, the time limit;
   about eight calls on each of four datasets).
   Set `SUBMITTED_RESULTS` to the submitter's self-reported TabArena-Lite per-split CSV for each config
   (`{"<Name>_c1_default": "<path>"}`); `audit` compares each with the hosted methods. Read only CSVs
   from a submitter's release; never unpickle their `.pkl` files. A `FAIL` stops the
   run: quote the line and raise it with the maintainer. A `probe` FAIL means the system raised; the
   line names the call that failed and the calls served before it. An outage fails the first call of
   a dataset. When only the decoy, relabeled or shuffled calls fail, rebuild that request locally
   (column types, value ranges) and look for an input the server cannot handle before reading it
   as a refusal of the probes, then rerun the dataset; the Chakra-Tab audit's 503s on decoys came
   from `uint8` columns turned into negative floats, which the decoys now avoid. Read the details of
   every `WARN` and report them. The JSON lands in `tmp_scripts/eval_output/<benchmark_name>/`; name it in the log entry.
4. `smoke` (key needed): every config on three small tasks through the official pipeline, one call
   each. Report the errors and the train and inference times. With `SUBMITTED_RESULTS` set, `smoke`
   then compares each config's errors with the self-reported ones on the same splits (TabArena-Lite
   is split 0, which the smoke runs): `compare_reproduced_results` in `tabarena.tools.audit_system`,
   one `SMOKE [verdict] reproduced` line per config and `reproduction_smoke.json`. A system that
   seeds its fit from the split matches the submitted errors up to float noise (relative 1e-4); an
   unseeded one passes within noise. A `FAIL` (our errors more than 10% above the submitted ones at
   the median) stops the launch: the submitted numbers came from something other than what the API
   serves us, so raise it with the maintainer. Report every `WARN` (median off by more than 2%, or a
   split outside 0.8x to 1.25x).
5. `setup` writes the job JSON and prints one `sbatch` command (`SlurmSingleNodeSetup`: an on-demand
   `cpuhighmem16` node, `NUM_WORKERS` items in flight; the client needs no GPU, and a spot node would
   restart a multi-day run). `--scheduler array` instead spreads the items over CPU nodes with
   `array_job_limit=NUM_WORKERS`. Default to hand-off for the launch: the maintainer exports the key
   in the shell that runs `sbatch` (the job inherits it). Resubmitting the same command resumes.
6. Monitor the single job with `squeue -j <id>`, the `results.pkl` count under
   `<WORKSPACE>/output/<benchmark_name>/data` against the expected total, and the runner log
   `<WORKSPACE>/slurm_out/<benchmark_name>/<id>/run.out` (one START and one OK / FAILED line per item;
   each item's own log is in `items/`). HTTP 429 or 5xx failures mean too many requests in flight:
   lower `NUM_WORKERS`, then resubmit after the job ends.
7. `eval` as in Step 7. It ends with the same comparison on every split the submission covers (all
   51 TabArena-Lite tasks, `EVAL [verdict] reproduced` lines and `reproduction_eval.json`); report
   the verdict next to the leaderboard. Say in the report that API timings are wall-clock at the client, including
   the network and the provider's queue, and that an API which fits and predicts in one call records
   its whole fit as `time_infer_s` with `time_train_s` near zero, so its Pareto position against
   locally timed methods is not comparable.
8. The log entry (Step 8) adds the audit and reproduction verdicts and JSON paths, `NUM_WORKERS`, the partition, and
   the API version or model id when the results record one (`method_metadata` in `results.pkl`).

`upload-method` accepts the client node's `compute="cpu"` against the provider hardware that a
`closed-source-api` system declares in `info.py` (a warning, not an error).

## Notes

- The scripts target TabArena-v0.1 (`TabArenaContext`, `TabArenaV0pt1ExperimentBundle`,
  `TabArenaEvalConfig`). BeyondArena is a different eval shape (`BeyondArenaContext`,
  `BeyondArenaEvalConfig`, `BenchmarkRun` comparisons); adapt
  `packages/tabflow/experiments/legacy/run_beyondarena.py` for that instead. For a foundation model on `core2k`
  at every size, split the plan into two `ModelJob`s by table size: `TaskSubset(subset=["core2k", "medium|large"])`
  with a 16 h `time_limit` and `TaskSubset(subset=["core2k", "!medium", "!large"])` with BeyondArena's 4 h default
  (the Kumo-Tabular and Seldon runs in `BENCHMARK_LOG.md`), launched on one pool, the long group first. `setup` then
  warns, for the second group, that the first launch "still has N bundle(s) not done" and would be fitted twice;
  the two groups cover disjoint datasets, so that warning is a false alarm here.
- Both evals compare the new method with individual models only. On TabArena, `TabArenaEvalConfig` does this by
  default (`exclude_systems=True`, `exclude_api=True`); on BeyondArena, pass `exclude_systems=True` and
  `exclude_api=True` to every `compare` call (`INCLUDE_SYSTEMS = False` in `run_beyondarena.py`). Either way the
  systems and API methods, such as AutoGluon or TabPFN-3.5-Thinking, stay out of every number and figure, as in
  the leaderboard's default models-only view. Add them only when the maintainer asks (set both flags to `False`),
  and say in the report which field the numbers come from. A new method that is itself a system or an API method
  stays in the field.
- Systems on BeyondArena run with an 8 h time limit (models: 4 h). `BeyondArenaResourcesSetup` applies it to every
  system job (`system_experiments=True`) without a `time_limit` of its own. For a hosted API, check that the API
  accepts that budget for the config being run (TabPFN-3.5-Thinking takes 8 h only at `effort="max"`), and give each
  arena's config its own leaderboard name when they differ ("TabPFN-3.5-Thinking (xhigh)" on TabArena,
  "TabPFN-3.5-Thinking (max)" on BeyondArena).
- SLURM tasks import the checkout live over the shared filesystem (SkyPilot workers use the archive
  staged at `setup`). Do not pull, rebase or edit package code in that checkout while an array runs;
  a task that starts during the change fails on a half-updated registry. Test-only edits are safe.
- `benchmark_name` is a cache key: reuse it unchanged across relaunches and `eval`; change it only
  for a genuinely new run. The setup refuses a `benchmark_name` whose cached results were fit under
  another validation protocol than the context enforces; that is a new run, not a relaunch.
- The context asserts the arena's validation protocol (TabArena: 8 folds x 1 set) on every bagged
  experiment; a plan never needs to set fold counts, and a custom protocol is a deliberate
  `official_validation_protocol=False` run that must be named in the log entry and the PR.
- `ModelJob(name=...)` groups jobs by hardware; models sharing a `name` and identical settings share
  one `sbatch` command. Give GPU and CPU models different names to split them.
- `"all"` configs on a CPU model is about 200 configs across 816 splits; `setup` splits the array at
  `max_array_size` (29,999) automatically and `--array=...%100` caps concurrency per array.
- The `smoke` subcommand imports `tests/tabarena/models/smoke_configs.py` from the repo root, so the
  script must stay under `tmp_scripts/` (it derives the root from its own location). Run every
  python entry point (`smoke`, `setup`, `eval`) from the repo root with `python -P`: a directory
  named `autogluon/` on `sys.path[0]` shadows the installed AutoGluon and empties the model registry.
- Before the cluster run, `python -P -m tabarena.tools.audit_warmup --model <Method>` shows whether the
  model's timed fit and predict still import packages or load weights cold; fix that in the wrapper
  (`warmup_modules`, a `shared_weights` declaration) rather than paying it on every item.
  `python -P -m tabarena.tools.audit_pickle --model <Method>` does the same for the pickle: a `FLAG`
  means the timed fit copies a per-row state on every item.
- Weights on the cluster: `setup` prefetches the selected models' checkpoints on the head node and,
  when every selected model prefetched (`offline_weights="auto"`), the jobs run with `HF_HUB_OFFLINE=1`
  and `AG_FETCH_PRETRAINED_WEIGHTS=false`, so a cache miss fails the item instead of downloading inside
  the timed fit. The HF cache must be shared between head and compute nodes. Copying the weights onto
  node-local scratch is opt-in (`GCPSlurmSetup(node_staging=NodeStagingSetup(stage_weights=True))`);
  the warm-up pre-loads them untimed either way.
- Two warm-up steps are opt-in until measured on the cluster: the Ray import-only worker pool for CPU
  bags (`TABARENA_RAY_WORKER_WARMUP=1`) and the CUDA kernel probe (`TABARENA_WARMUP_KERNELS=1`). Before
  a campaign, launch one `TaskSubset(subset="lite")` bundle of a CPU booster and one of a GPU model with
  the variable exported in the submitting shell (`--export=ALL` carries it), then read
  `warmup_report.ray` and the fit timings with `audit_warmup --results`; make them defaults only when
  the workers were reused or the probe saved time.
- SkyPilot runs go through the cluster's `sky` CLI and the shared API server (endpoint
  `http://skypilot-api:46580`, preset on login nodes), which resolves `RTXPRO6000:1` to a spot
  `g4-standard-48`. The template pins the cheapest spot regions (`CHEAP_SPOT_REGIONS`, see Step 5,
  "Spot region"); with `infra=None` the server picks the regions itself. The default card is the
  same RTX PRO 6000 as the SLURM partition (`fake_memory_for_estimates` 96 on both; the template's
  `_scheduler_setup` returns the pair). A preempted worker job is recovered by SkyPilot and resumes
  the bundles it owns; a cancelled launch leaves orphan claims that the next `setup` re-enumerates.
  Workers never fetch datasets or weights from OpenML or the Hub: `setup` seeds the tasks it materialized
  (upgrading legacy BeyondArena pickles in place) and the models' weights (prefetched once on the head
  node with its own token) into the shared prefix `<bucket>/tabarena/cache` (`dataset_cache_uri`),
  verifies it and prints two summaries; the worker pulls the weights at start and a dataset's entries
  before its first item, and loads with `HF_HUB_OFFLINE=1` when every model is seeded. A `not cached on
  this node`, `MISSING remotely` or `not seeded` line means the workers download those themselves (gated
  weights then need `HF_TOKEN` in `secrets`).
- Spot partitions preempt; requeued tasks show up as `requeued` in the progress line and are not
  failures. Throughput on `gpurtxpro6000flex` is bounded by node provisioning (about 30 concurrent
  tasks was typical), so a full GPU run of a foundation model takes around half a day.
