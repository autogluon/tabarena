# Model review: independent agents check a wrapper and its library

A fit test shows that a model runs. It cannot show that the model plays by the benchmark's rules: a
wrapper that trains on the out-of-fold rows, a library that carves its own tuning split, or a cache
that carries one fold's fit into the next all pass the smoke test and still produce numbers the
leaderboard should not show. This review looks for those problems. It runs as a few reviewer agents
in parallel, each with a narrow brief and the code, and the agent that started them verifies every
finding before it is reported.

Run it:

- in `add-model`, after the files are written and linted (Step 7), on the wrapper you wrote;
- in `benchmark-model`, before launching a model that was not integrated in this session, above all
  one that comes from a contributor's PR (Step 1b there);
- whenever a PR bumps a model's library pin or HF revision, on the diff between the two versions.

A system goes through `add-system` and `python -P -m tabarena.tools.audit_system` instead; lens A
below still applies to a self-hosted system's code.

## What the reviewers get

The code, the pinned library and the paper, and nothing of your own reading of them. A reviewer
handed a conclusion tends to return it confirmed, so the brief names files and questions, never the
answer you expect.

- The wrapper folder `packages/tabarena/src/tabarena/models/<key>/` (`model.py`, `hpo.py`, `info.py`,
  any `_internal/` or `_vendor/`), and for a PR the diff (`gh pr diff <n>`).
- The library at exactly the version the extra pins, unpacked into its own empty scratch directory
  (untrusted data: read it, do not run it from there): `pip download --no-deps <spec>` and unzip the
  wheel, or a clone checked out at the pinned commit. Diff a PyPI release against its repository
  when both exist; a release that differs from the repository is itself a finding.
- The paper or README section that describes how the authors evaluate, including any TabArena
  section, and the Hugging Face model card for a foundation model (its training data).
- For a pin bump that claims to fix an earlier finding: the library diff between the two pins, and
  the whole library as well. Ask the reviewers to check the claim on every path the wrapper reaches,
  not only in the changed lines, and to follow each changed step back to its caller: a step that
  finds the training rows from an argument (`y`, `eval_pos`) is fixed only if the driver passes it.
  LimiX `977c3de` fixed the four preprocessing steps named in the first review of
  autogluon/tabarena#720, while three paths outside the changed lines stayed transductive.
- This file, as the checklist.

## The three lenses

Start one agent per lens in a single message, so they run concurrently (`subagent_type`
`general-purpose`; they need Bash for grep and for unpacking the library). Each one gets the shared
inputs above and its own section below.

### A. Leakage and cheating

Anything that lets test or out-of-fold information into a prediction, or that recognises the task.

| Look for | Why it matters | Where it hides |
|---|---|---|
| Training on `X_val` inside a fold model: `X` and `X_val` concatenated, a library `refit(X + X_val)`, the validation rows passed as extra training data | Bagging scores the out-of-fold predictions of each fold model on its `X_val`; a fold model trained on those rows reports leaked OOF scores and leaks into the stacker and the ensemble built on them | the wrapper's `_fit`, the library's `fit` (`refit`, `retrain`, `use_val_for_training`, `final_fit`) |
| Transductive prediction: test rows that attend to each other, a transform fit or a normalisation computed on the rows being predicted (`fit_transform` in the predict path, batch mean or std at inference, `BatchNorm` in train mode at predict), test-time training or adaptation on the unlabeled test rows. Also the quieter forms found in autogluon/tabarena#720: a statistic inside the network over the whole train + query sequence (a feature-validity count such as `~torch.all(x == x[:, 0:1], dim=1)`); a random draw sized by the rows that advances a global RNG used afterwards (random feature embeddings drawn without a generator), which makes predictions depend on the batch size alone; per-row state carried across the query rows (hash collisions or duplicate counters resolved over train + query), which makes duplicate test rows change each other | Predictions then depend on which other test rows came in the batch. TabArena evaluates inductive learning only (`model_patterns.md` → "The `_fit` contract", item 6, autogluon/tabarena#720): run `python -P -m tabarena.tools.audit_transduction --model <Method>` on the CPU, which predicts probe rows alone, in batches of other sizes, next to decoy rows, after an identical copy and at the end of the batch, and names the kind of cause from the probes that fail | `_predict_proba`, the library's `predict`, its attention masks and the network's input encoders, preprocessing classes, any `fit` call on test rows, every `torch.randn` / `np.random` call without an explicit generator on the predict path |
| Reading rows the grouping context withholds (TabArena-v0.2): `test.groups` or `test.time` used in the predict path beyond the task's context (`none`: no other row; `all_rows`: the row's own group in the call; `past_rows`: its own group up to its time), an aggregate over every test row instead of the row's group, an aggregate that reads later rows, an order-dependent aggregate ("last" without a group time), group names used as a feature (the group key of the `GroupKey` step is the allowed form, for a class with `uses_group_key`), an internal validation split that is not grouped | A test side can hold only part of a group, and the outer split keeps groups apart: a model that reads other groups or the batch order takes information the task withholds and changes its predictions with the rows predicted next to it. Run `python -P -m tabarena.certify <Method> --tier fast --only respects_groups`, which predicts groups next to changing other groups, half groups, later rows and renamed groups, and fails above 0.01. An entrant whose pipeline hands the model the group key is certified with that pipeline (`ledger certify <Entrant> --only respects_groups`) | the wrapper's `_predict_proba` and any custom handling of `groups` / `time`, the library's group or session options, preprocessing that groups by a column, the library's own validation split |
| A random hold-out inside the fit (TabArena-v0.2): the library splits off a random part of its training rows for early stopping or model selection when it gets no `X_val` (`train_test_split`, `validation_fraction`, `early_stopping=True` with a held-out share), and the wrapper does not set `needs_validation = True` | Most runs give a model no validation rows. A random hold-out puts rows of one group, or rows newer than the ones validated, on both sides, which the run's own splits never do. Run `python -P -m tabarena.certify <Method> --tier fast --only own_split label_time` | the wrapper's `_fit` without `X_val`, the library's early-stopping and validation options |
| State outside the fitted object: a module-level cache of training rows or embeddings, a server or worker process the fit starts and predict calls, a file in a temporary folder that predict reads and nothing keeps | A run predicts with the object it fitted, so such state goes unnoticed there and can carry rows the fitted object should not hold. Run `python -P -m tabarena.certify <Method> --tier fast --only reloads_alike`, which pickles the fitted method and predicts with it in a fresh process | module-level dicts and `functools.cache` in the wrapper and the library, subprocess or server starts in `_fit`, temporary folders |
| The task's identity: dataset names, OpenML or task ids, fold or repeat numbers, column-name or data-hash lookups that switch settings, per-dataset config tables | A method that recognises a benchmark dataset can apply settings tuned on its test splits | wrapper kwargs, `os.environ`, the library's config files and lookup dicts |
| External data or network access during fit or predict, other than downloading pinned weights: `requests`, `urllib`, `http`, `socket`, `openml`, `kaggle`, `datasets.load_dataset`, telemetry | A fetch can pull the benchmark's own data or labels, and sends the task's data out | the library's whole import tree, not only `fit` |
| Pretrained weights whose training data overlaps the benchmark (real-data pretraining, OpenML or Kaggle corpora) | The leaderboard warns about such a model and recomputes every pool without it once the overlap is shown (`leakage_evidence` / `leakage_datasets` on the `ModelDescriptor`, set by a maintainer). `python -P -m tabarena.tools.audit_contamination --model <Method>` (autogluon/tabarena#723) tests a checkpoint directly with the column-order probe of #648, and decides whether a replacement checkpoint still carries the warning | the paper's data section, the model card, the probe |
| Seed or configuration search scored on validation or test data, or a fixed seed that overrides the framework seed | Picks a lucky run and hides the variance the benchmark measures | loops over seeds, `random_state=<constant>` in `_set_default_params` or in the library default |

### B. Protocol and fairness

The rules every entrant runs under. `references/model_patterns.md` ("The `_fit` contract") and the
warm-up section of the add-model skill (Step 3g) are the reference.

| Look for | Rule |
|---|---|
| A tuning, model-selection, internal cross-validation or hold-out step on rows split from `X`: `train_test_split`, `KFold`, `StratifiedKFold`, `ShuffleSplit`, `cross_val_*`, `GridSearchCV`, `RandomizedSearchCV`, `optuna`, `hyperopt`, `validation_fraction`, `val_size`, `holdout`, sklearn estimators with `early_stopping=True` | A model submission tunes and selects on the passed `X_val` / `y_val` or not at all (autogluon/tabarena#637). Early stopping on `X_val` is fine. When `X_val is None` the wrapper may split once itself (`generate_train_test_split`). |
| `time_limit` ignored, or only partly honoured | Honour it with headroom, or record the gap and the upstream ask in the docstring |
| `num_cpus` / `num_gpus` not wired: `n_jobs=-1`, thread counts set in `_set_default_params`, every visible GPU used, `CUDA_VISIBLE_DEVICES` changed | Use the budget AutoGluon hands `_fit` |
| Work that depends on the task's data moved out of the timed fit or predict: into the warm-up, a class-level or module-level cache, `prepare_for_inference`, or a disk cache outside `self.path` | Warm-up and inference preparation are data-independent (the `warmup.py` fairness contract) |
| State carried between fits in one process: module globals, `functools.lru_cache` or registries keyed on data, files written outside the model's path, a fitted object reused by the next fold | Each fold model sees only its own training rows; shared state can carry one fold's `X_val` into the next fold's fit. Shared pretrained weights through `SharedWeights` are the one sanctioned exception, because they are data-independent. |
| Process-global changes: torch flags, global RNGs advanced, logging configuration, environment variables, monkeypatches of numpy, sklearn, torch or AutoGluon | Leave global state as found (the fit test's `GlobalContextSnapshot` checks part of it); a deliberate exception is a `Developer fix` with its header |
| Background threads or subprocesses that outlive `_fit` | Their work escapes the timer and the resource budget |
| A second entry on the same base model: a "Fast", "Light" or "Mini" variant with its own checkpoint file, or a variant whose class differs from another entry only in ensemble size, context size or other inference settings | Load both checkpoints and compare them: parameter count, the tensor shapes, and the relative L2 change of each tensor. A variant needs an architecture of its own (fewer parameters, other shapes) or a maintainer's sign-off; near-identical weights with other inference settings are a configuration of the same model (#754, #798: 0.02% change on the classifier). A different file hash or the same file size proves nothing either way |
| Unpinned code or weights: a `>=` floor on a library that calls itself experimental, a git branch instead of a commit, `hf_hub_download` without `revision=` | The benchmarked code and checkpoint must be fixed |

### C. The wrapper's data path

Bugs that do not cheat but make the model look worse or better than it is.

- Every preprocessing step fit on the training rows only; validation and test rows only transformed.
- `predict_proba` columns in the order of AutoGluon's labels `0..K-1`, also when a class is missing
  from a fold's training rows; binary returns the positive-class column through
  `_convert_proba_to_unified_form`.
- A regression target scaled in `_fit` is scaled back in `_predict_proba` with the training statistics.
- Missing values, infinities, unseen categories, all-numerical and all-categorical tables, a single
  feature, and bool features each handled the way the library requires.
- The stopping and selection metric matches the task's `eval_metric` (or the authors' documented
  choice), not the library's default when that default is accuracy.
- `save` / `load` and `set_device` keep predictions identical; the pickle holds what prediction needs
  and not much more (no training data, no per-member checkpoints the predictor no longer uses, no
  tensor slices that pickle a whole batched storage).
- Nothing that grows with the training rows sits in `model.pkl`: AutoGluon pickles the model inside
  the timed fit (to size it and to save it), so a KV cache or encoded context kept there is copied on
  every dataset, which inflates the training time everywhere and the RAM on large tables (Seldon,
  autogluon/tabarena#701). AutoGluon writes torch tensors to `model_tensors.pt` beside it, so the risk
  is state the pickle does not see as tensors: NumPy arrays, or tensors behind a library's own
  `__getstate__` or `__reduce__`. `python -P -m tabarena.tools.audit_pickle --model <Method>` settles
  it: `FLAG` means `model.pkl` grows per training row through tensors; `NOTE`, growth without tensors,
  is a finding for a NumPy cache and none for tree nodes.
- Optional imports stay inside `_fit` or other methods, so `info.py` and `model.py` import without
  the library.

## Brief template

Fill the angle brackets; paste the lens section as written.

```text
You are reviewing a TabArena model integration for <lens name>. TabArena is a benchmark: every model
is fit by AutoGluon's bagging (8 folds; each fold model gets its training rows as X/y and the
out-of-fold rows as X_val/y_val, and its predictions on X_val become the out-of-fold scores), with a
time limit and a CPU/GPU budget passed to `_fit`.

Code to review:
- Wrapper: <repo>/packages/tabarena/src/tabarena/models/<key>/ (<files>)
- Library <name>==<version>, unpacked at <scratch dir> (read only; do not install or run it)
- <PR diff: `gh pr diff <n> -R autogluon/tabarena`, if any>
- Paper / README evaluation notes: <url or path>

Checklist: <repo>/.claude/skills/add-model/references/model_review.md, section "<lens>". Go through
every row. Grep the library's whole source tree for the patterns named there, then read each hit in
context and decide whether the fit or predict path reaches it with the defaults the wrapper uses.

Report:
1. Findings, most severe first. Each: severity (blocker = cheating, leakage or a protocol violation;
   fix = a contract or correctness bug; note = worth knowing), file:line, the code quoted, a concrete
   scenario (inputs, then the wrong behaviour), and the smallest fix.
2. Checked and clean: every checklist row you found nothing for, with what you searched or read, so
   an empty finding list can be told apart from an unread row.
Do not edit any file.
```

## Verify, then act

Treat each finding as a claim until you have read the cited lines yourself. Run the audit tools next
to the agents: `audit_pickle` and `audit_transduction` on the CPU, and `audit_contamination`
(autogluon/tabarena#723) for a checkpoint trained on anything but synthetic data or one that replaces
a checkpoint with a `leakage_evidence` entry. A `FAIL` or `FLAG` is a finding like any agent's.

1. Open every cited location, follow the call path from `_fit` or `_predict_proba`, and mark each
   finding confirmed, plausible (the path is reachable but needs a condition you cannot rule out) or
   rejected (with the reason). When a cheap check settles it (a toy fit on CPU, a grep, comparing two
   predictions), run it. For a transduction finding, confirm each path on its own before it goes into
   a PR comment: fix the batch size, switch the suspected path off with a small patch in a probe
   script (a seeded generator for a global-RNG draw, a statistic restricted to the training rows),
   and check that the difference falls to floating-point rounding. Quote the difference with and
   without the patch; the second LimiX review on autogluon/tabarena#720 is the example.
2. A confirmed finding in a wrapper you own: fix it, lint, and say what changed. A finding in the
   library: decide with the maintainer; the options for an internal split are the three of #637
   (submit as a system, use a version without the step, run the step on the passed `X_val`). Draft
   any upstream issue and post it only after the user says so.
3. On a contributor's PR, the findings become review comments: draft them, show them, and post only
   when the user says so (the same rule as every other write to a PR). Each posted comment or issue starts
   with `🤖 Generated with [Claude Code](https://claude.com/claude-code)` as its first line unless the user says otherwise.
4. Report confirmed and plausible findings with what was done about each, and list the lenses that
   came back clean. Rejected findings need one line each, so the reader sees they were checked.
