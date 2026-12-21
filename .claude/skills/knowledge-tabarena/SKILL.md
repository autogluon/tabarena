---
name: knowledge-tabarena
description: The TabArena-v0.2 protocol as numbered rules, with the code that holds each rule, a glossary and the decision log. Use this skill whenever a question is about what the v0.2 benchmark requires or allows, e.g. "may a method use the test rows together", "what runs on the fit clock", "which seed does the refit get", "when is a method complete", "what does certify check", "why was X decided". The action skills cite these rules by id (`R-TIME-1`), and a test resolves every id and every code pointer.
user-invocable: true
---

# TabArena-v0.2: protocol rules, glossary, decisions

This is a reference. It states what the v0.2 run path does and where the code holds it, so that an answer or a
review can cite a rule instead of rereading the code. The legacy arenas (TabArena-v0.1 and BeyondArena) follow
AGENTS.md, and nothing here applies to them unless a rule says so.

How to use it:

1. Find the rule by its group below and cite its id, for example `R-ACCESS-2`.
2. Open the pointer in the "Held by" column before you rely on a detail. The pointer is a file and a name in it;
   `tabarena/...` lives under `packages/tabarena/src/`, `tabflow/...` under `packages/tabflow/src/`.
3. A rule marked "planned" is decided and has no code yet. Say so when you cite it.
4. A number marked as a working value is not final. The pilot sets it and the protocol freeze signs it.

When you change the protocol, change the rule in the same pull request. `tests/tabarena/test_knowledge_skill.py`
fails when a rule id is cited that does not exist, when an id is used twice, or when a pointer names a file or a
name that is gone.

## Principles

- One function, `run_item`, runs one config of one method on one outer split. Every other part is called by it.
- A model and a system run through the same function and write the same record.
- Every stage has a default that a method can replace by naming another element, and the record names what ran.
- Nothing falls back. A run that cannot finish is a failure with a record, and a person decides what it means.
- A method cannot tell which dataset it runs on, and no rule of the benchmark depends on a dataset's identity.
- Whatever a method names runs on its own clock.
- Results are written once. A correction is a new upload.

## Rules

### Data access

| Id | Rule | Held by |
|---|---|---|
| R-ACCESS-1 | Test labels are read in one place, `Split.score`. | `tests/tabarena/run/test_item.py::test_access_order` |
| R-ACCESS-2 | Test rows are read after `fit` has returned, and they go only to `predict`. | `tabarena/run/item.py::run_item` |
| R-ACCESS-3 | A method receives `TrainData`, a `FitContext` and later `TestData`. It never holds the split or the task, and `TaskInfo` names no dataset. | `tabarena/method/context.py::FitContext` |
| R-ACCESS-4 | A method may use all test rows together when it predicts. This is allowed for now and recorded per method. | `tabarena/certify/checks.py::joint_prediction` |
| R-ACCESS-5 | A method's predictions do not move when the test labels are shuffled, beyond its own run-to-run noise. | `tabarena/certify/checks.py::ignores_test_labels` |
| R-ACCESS-6 | A method never keys behaviour on a dataset's identity. Certify fits on copies with renamed and permuted columns and records a method that reads column names. | `tabarena/certify/checks.py::column_names` |
| R-ACCESS-7 | A fit and a predict call a host on another machine only when the method states `remote=True` in its settings, as an API method does. A download belongs in the warm-up, and no phase calls a host that serves public datasets. | `tabarena/certify/checks.py::called_hosts` |
| R-ACCESS-8 | A pretrained model does not predict the test rows of a release better in their published column order than in another one. Certify asks this in its `contamination` tier, on the tasks of a release with numeric and categorical features only, for a model of the registry. The arena does not require the tier yet. | `tabarena/certify/checks.py::contamination` |

### Tasks and releases

| Id | Rule | Held by |
|---|---|---|
| R-TASK-1 | The task comes from Data Foundry: the outer splits, the metric, the column roles and the root seed are data of the release, and TabArena has no task class of its own. | `tabarena/run/item.py::open_split` |
| R-TASK-2 | `fit_key` names what a fit sees and keys records and prediction files. A change that only the scorer reads is a rescore and moves no file. | `tabarena/store/rescore.py::write_rescored` |
| R-TASK-3 | A run reads its task and its feature cache entries from a mirror that was prepared once for the batch. An item downloads nothing. | `tabarena/run/item.py::stage` |
| R-TASK-4 | The scorer comes from the task's metric spec. A metric that is not known is an error and is never replaced by another one. | `tabarena/pipeline/post.py::validation_error` |
| R-TASK-5 | The row budget of a task is a hard cap for every sampler. | `tabarena/pipeline/checks.py::check_row_sampler` |
| R-TASK-6 | The feature cache entries of a batch are computed once from its plan (`tabflow features`), for every cached step, task and outer split, on the rows the feature steps of the items are fitted on (the rows Data Foundry drew, also under a sampler that draws within them, or a sampler's own draw); for a study that samples its test side an entry holds the sampled test rows and is named by them as well, so it is never read in place of an entry of the whole side. The data seed of a split is the same for every method and config, so methods whose steps are fitted on the same rows share an entry, and a later run of the same study reads it after `tabflow prepare --features` fetched it. Entries are published to a cache of their own (a Hub dataset repository, a branch of one, or a folder), never into a release, and an entry that exists is neither computed nor written again, also when two maintainers publish at once. Where the steps before a cached step leave none of its columns on a split, the build writes a note in place of the entry (`.unused`), which the check of a launch that requires its cached steps reads for the items with that sampler, those steps and that data seed. An entry stores the seconds of the machine that computed it, so the entries of a real run are built on the kind of machine its items run on (`tabflow features --backend`, which keeps them in the run store, then `--collect`); entries built on a login node are for tests. | `tabarena/run/item.py::build_features` |
| R-TASK-7 | Launch a leaderboard run and a smoke run with `tabflow launch --require-features`: every cached feature step is then read from the cache and a miss fails the item, so no machine computes its own columns and every method reads the same ones with the same seconds. Such a launch needs a mirror, and with one the launching machine sees it starts no machine while a step has no entry in it. A feature step is not reproducible to the bit across machines in general. The text step's SVD is computed in double precision, and the components of equal singular values still are any basis of their space. | `tabarena/pipeline/feature_cache.py::FeatureCache` |

### Clocks and budgets

| Id | Rule | Held by |
|---|---|---|
| R-TIME-1 | The fit clock covers a sampler the method named, every feature step (computed, or the stored seconds of a cache hit), the inner splits, every fit and validation prediction, the refit, and fitting calibration and the decision rule. | `tabarena/run/item.py::run_item` |
| R-TIME-2 | The predict clock covers the feature steps on the test rows, the predict call, and applying calibration and the decision rule. | `tabarena/run/recorder.py::CLOCKS` |
| R-TIME-3 | Loading, staging, warm-up, the default sampler and loading for inference are timed as infrastructure and charged to no method. | `tabarena/run/recorder.py::Recorder` |
| R-TIME-4 | A work item has one `Budget` with a fit limit, a predict limit and a set-up limit. Everything on the fit clock shares the fit limit. The budget follows from the task and is the same for every method. | `tabarena/run/budget.py::Budget` |
| R-TIME-5 | The budget values are a policy, stated by the leaderboard's config. Working values: 4 hours a fit and 4 for its prediction whatever the size of the task, 15 minutes of set-up, and two fit budgets for a system. A config can scale the fit limit with the task instead (`ScaledLimit`: `5 * sqrt(train cells)` seconds held between one and ten hours, with the train cells of a task as its train rows times the columns the default feature steps hand a model, `BudgetPolicy.features`). A run under other limits is a study. | `tabarena/contexts/tabarena_v0pt2/arena/config.py::TabArenaV0pt2Alpha` |
| R-TIME-6 | The launcher enforces every deadline from outside the item's process. A method's own handling of its time limit only decides whether it stops in time. | `tabflow/launcher.py::watch` |
| R-TIME-7 | `warmup` sees no data and `prepare_predict` sees no test rows. Both are untimed and have the set-up limit as their deadline. A timed fit imports nothing the warm-up missed. A system without a warm-up of its own does its imports inside its timed phases, out of its own budget: certify records them and holds no gate on them. | `tabarena/certify/checks.py::warmup` |
| R-TIME-8 | A bag that finishes its first repeat in time counts with the repeats it finished, and the record says how many. | `tabarena/method/report.py::FitReport` |
| R-TIME-9 | Time per 1,000 rows is computed in evaluation from stored seconds and row counts, never while a run is timed. A measure of the fit is per 1,000 rows a fit gets by default on the split, one of the prediction per 1,000 predicted rows, an end-to-end one per 1,000 rows of both, and a leaderboard states each next to the seconds. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::PER_1K` |
| R-TIME-10 | A feature step read from the cache counts on a clock with the seconds its entry stored, and the seconds its read took are on no clock. The record, the time left a method is told, the deadline of the clock and a cap on the feature steps all count this way. | `tabarena/run/recorder.py::Recorder` |
| R-TIME-11 | The warm-up of an item knows the problem type of its task, and an AutoGluon model class is then fitted once on made-up rows of that kind, with the config and the method's cheap settings, as on the legacy arenas. The random state is the same after it. `prepare` warms without a problem type and runs no such fit. | `tabarena/method/autogluon.py::AutoGluonMethod` |
| R-TIME-12 | A leaderboard holds the clocks of every finished record against the arena's budget for its task. A record whose fit or predict clock is past the deadline ran under another budget and is no record of its planned item, so its method is incomplete. A study store is not held against the arena's budgets. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::method_state` |
| R-TIME-13 | The train time of a leaderboard is the time to deploy: the feature steps once per entry, and the fit clock of every trained config without them (all tried configs of a tuned or ensembled entry, a failed one with what it was charged). The time to infer is the feature steps on the test rows once and the model predict of every predicting config. A leaderboard also states the end-to-end time, the model fit, the final fit (the refit, or the whole model phase of a fit without one), the feature steps and the model predict. The machine time of an entry is measured and on no leaderboard. | `tabarena/contexts/tabarena_v0pt2/tuning.py::Tuner` |
| R-TIME-14 | The cost of an entry is its seconds times the spot price of the machine of each record, from a dated snapshot of the cloud catalog. A record maps to its machine by the CPUs and GPUs it states; one that maps to none has no cost, and a cost that a cell lacks is on no leaderboard. | `tabarena/contexts/tabarena_v0pt2/arena/prices.py::usd_per_hour` |

### Failures

| Id | Rule | Held by |
|---|---|---|
| R-FAIL-1 | Nothing falls back: the benchmark never substitutes a subsample, a cheaper config or another prediction. | `tabarena/run/item.py::run_item` |
| R-FAIL-2 | Every failed item has a failure record with an exit cause. The item writes it for an exception, and the launcher writes it for an item it killed. The launcher's record names the dataset build and the lock of the item's last heartbeat, so a killed item counts for its release. | `tabarena/run/item.py::record_failure` |
| R-FAIL-3 | A method is complete when every failure is fixed and rerun, or signed off as unfixable by a maintainer with a class and a written reason. Fixing comes first: a sign-off is the maintainer's decision for a real run after the fixes were tried, and nobody makes it for them. Only infrastructure failures and preemptions are rerun automatically. | `tabflow/triage.py::triage` |
| R-FAIL-4 | A method has one of three states: complete, complete with exclusions, incomplete. An incomplete method enters no leaderboard. A dataset whose build the release a method ran on does not hold counts for no state: the method is partial, it is evaluated on the datasets it has, no value is imputed on the others, and its leaderboard row is marked. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::method_state` |
| R-FAIL-5 | Imputation happens only in evaluation. Working values: the random forest default stands in, and only the failed splits are imputed. A limit on an entry's imputed share (such as 5%, which would keep it out of the headline) and on a dataset's failed share (such as a third, which would impute the dataset whole) are available and off for now. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::EvaluationSettings` |
| R-FAIL-6 | A size limit is data on the method's class, depends only on size and is known before the run. A task beyond it is unsupported input, checked against the largest single fit. | `tabarena/method/settings.py::largest_fit_rows` |
| R-FAIL-7 | Not allowed: thresholds placed around the failing datasets, extra time or other hardware for some items of a task. A budget and the machine tier follow from the size of the task alone (its train rows times the columns the default feature steps hand a model), are set before the run, and hold for every method: a task with more train cells than the bound of the plan (`BudgetPolicy.large_above_cells`) runs on the large machine tier, and workers take the items of their tier (`tabflow launch --machine large`). | `tabarena/run/budget.py::BudgetPolicy` |
| R-FAIL-8 | A worker that is told to end while its host is nearly out of memory records its item as out of memory, and the item is not run again. A scheduler with a memory monitor of its own (the Ray of a SkyPilot node, at 95% of the host) ends a job before the launcher's guard acts, and without this rule the item would use up its attempts as preemptions. | `tabflow/launcher.py::MemoryWatch` |
| R-FAIL-9 | A failed item runs again in one of two ways. `tabflow rerun` asks for one more attempt in the same run and environment, for a crash that came from outside the method; the failed attempt and its record stay, and the next attempt runs on the machine tier of its task like the first (R-FAIL-7). After a fix in the code, `tabflow triage --rerun-store` plans the items into a new run store as the attempts after their latest ones in the run and in its earlier reruns (`--earlier-rerun`), so the item folders of the run and of its reruns pack into one upload, in which the last attempt governs. A rerun item keeps the budget and the study it was planned with, unless the fix is in the plan itself: then the items are planned again into a store of their own and `--replan` gives the reruns the budget, study and machine tier of that plan. The attempts an item gets by itself count from the attempt it was planned as or asked for. An item that lost its preemptible machine in every attempt is asked for once more and finishes on a machine that is not preempted: the workers of `tabflow launch --on-demand --all-items` take an item whether it was planned for a preemptible machine or not (on its machine tier, `--machine`), and machines that may be preempted never take the items planned to avoid them. | `tabflow/worker.py::runs_again` |
| R-FAIL-10 | A test or smoke run ends with no failed item and no imputed cell. The `smoke` study gives every method the same small sample of the train rows and of the test rows (each at most 10,000 rows and a million cells, so a wide task gets fewer rows, and never fewer than 1,000), the default machine tier for every task, and limits that no registry method misses, so a failed item there is a defect of the method, the run path or the study, and it is fixed and run again. | `tabarena/contexts/tabarena_v0pt2/studies.py::SMOKE_ROWS` |
| R-FAIL-11 | A failure of the environment fails the job and no item. A worker computes on every card its machine has before it takes an item, whatever its launch gave it, and one that was given a GPU fails without a card. A launch refuses a card the installed torch holds no kernels for and a build of torch without CUDA. An item that failed because of the machine or the environment is not a result of its method: the environment is fixed and the items run again. | `tabflow/worker.py::check_gpus` |
| R-FAIL-12 | A method is told 85% of the item's memory (`FitContext.memory_gb`), so a method that stays inside what it is told stays below the memory guards of R-FAIL-8 and below the 90% from which a launcher counts a host as nearly out of memory. The item's memory is the limit of its cgroup inside a SLURM job or a container, and the machine's otherwise; the record keeps it. A system gets the share as its memory limit: AutoGluon takes the limit it is given as free memory, and told the whole machine it filled a 128 GB host in the pilot. A model fitted through AutoGluon gets the share when the item has less than 95% of the memory of its host (a SLURM job, a container): the warm-up states it before Ray starts, so the fold workers have it too. On a whole machine AutoGluon reads the free memory of the host, which knows what every process holds. | `tabarena/run/machine.py::METHOD_MEMORY` |

### Seeds

| Id | Rule | Held by |
|---|---|---|
| R-SEED-1 | Every seed is derived from the root seed of the dataset, which Data Foundry stores in the task spec, with the repeat, the fold, the config and the replicate. | `tabarena/run/seeds.py::Seeds` |
| R-SEED-2 | The data seed does not depend on the config, so every config of a method has the same inner folds on a split. | `tabarena/run/seeds.py::Seeds` |
| R-SEED-3 | Bag child k gets the model seed plus k when the method varies its seed per child, and the model seed otherwise. | `tabarena/run/seeds.py::Seeds` |
| R-SEED-4 | The one fit on all sampled rows (the refit, or a fit without validation) has a seed of its own. | `tabarena/run/seeds.py::REFIT_KEY` |
| R-SEED-5 | The adapter hands AutoGluon the model seed, never as a hyperparameter of the config. | `tabarena/method/autogluon.py::AutoGluonMethod` |
| R-SEED-6 | Replicate 0 is the leaderboard. Any other replicate is a study under its own name. | `tabarena/contexts/tabarena_v0pt2/context.py::TabArenaV0pt2Context` |

### Inner validation

| Id | Rule | Held by |
|---|---|---|
| R-VAL-1 | TabArena builds every inner split and hands AutoGluon explicit row positions. | `tabarena/pipeline/elements/validation.py::DefaultValidation` |
| R-VAL-2 | The default is 8 stratified folds, or 5 folds with 5 repeats at or below 500 rows. Grouped tasks keep a group on one side. Temporal tasks get blocked folds without the outer gap, as on BeyondArena, and entities stay apart where the outer split keeps them apart. | `tabarena/pipeline/elements/validation.py::DefaultValidation` |
| R-VAL-3 | By default the rows of a class with fewer than two rows, or fewer than two groups, are dropped from every fit. This holds for now and is revisited per model and tuning case. | `tabarena/pipeline/elements/validation.py::rare_class_rows` |
| R-VAL-4 | No method is handed folds. A model's adapter builds them from the splitter in its settings, and a system validates on its own. | `tabarena/method/system.py::SystemMethod` |
| R-VAL-5 | A method reports its validation as a typed object or reports none. The run checks the report: the rows are train rows, every validated row has one prediction per repeat, and no model validated rows of a group or unit that it also fitted. On a temporal task a cut of the inner folds can pass through a group or unit: its rows are validated where they fall and fitted by neither model. | `tabarena/pipeline/post.py::check_validation` |
| R-VAL-6 | A method names no validation only when its fit stops on no validation rows or its config fixes the rounds or epochs. | `tabarena/certify/checks.py::fit_without_validation` |
| R-VAL-7 | The sampler, the inner splits and the final model are fixed per method version. A config may set feature steps, calibration and the decision rule through `pipe.` keys, and nothing else. | `tabarena/method/settings.py::CONFIG_ELEMENTS` |
| R-VAL-8 | Tuning and ensembling simulations combine only configs that validated the same rows. | `tabarena/contexts/tabarena_v0pt2/tuning.py::Tuner` |
| R-VAL-9 | A bag child stops training on its validation fold, as in the legacy arenas. A fold can name a third row set for early stopping as an ablation; the adapter passes it on when the installed AutoGluon takes a third array per split, and refuses such folds otherwise. | `tabarena/method/autogluon.py::takes_stop_rows` |
| R-VAL-10 | The built-in splitters keep no gap. The ablation that keeps it (`DefaultValidation(gap=True)`, the study `temporal-gap`) drops it again when it costs a fold, or leaves a fold less than a tenth of the rows it fits on without the gap (`GAP_MIN_FIT_SHARE`). The folds then name the rule, the record lists it in `size_rules_fired`, and the entry gets the tag `gap dropped`. | `tabarena/pipeline/elements/validation.py::GAP_DROPPED` |
| R-VAL-11 | A model that runs without validation gets the config's `decision_validation` on a binary task whose metric takes labels: a holdout of a fifth of the train rows, then the final model fitted again on all rows. The decision rule then has validated rows to be fitted on (R-SCORE-10). On every other task it runs without validation. A method states its own or `None`; a system validates on its own (R-VAL-4). | `tabarena/run/plan.py::plan` |

### Scoring and post-processing

| Id | Rule | Held by |
|---|---|---|
| R-SCORE-1 | The validation error is computed by TabArena on the validated rows with the task scorer. It is not read from AutoGluon. | `tabarena/pipeline/post.py::validation_error` |
| R-SCORE-2 | The raw and the final test error are both stored. | `tabarena/run/record.py::RunRecord` |
| R-SCORE-3 | A method states the metric its fit uses as `fit_metric`: the task scorer, a metric name of its library, or none. The record stores what the fit used. | `tabarena/certify/checks.py::metric_in_fit` |
| R-SCORE-4 | Calibration is tried when the metric takes probabilities, and the decision rule when it takes labels. Each is fitted on validated rows and kept only when it lowers the task error on validated rows it was not fitted on. The temperature is not tried on a binary task whose metric reads the probability of the positive class through its order alone (ROC AUC, average precision, a top-k share or a Gini, on rows or on groups), because one temperature keeps that order; on a task scored per group the mean of a group moves, by an amount the calibration study measured at the level of the noise. The calibration scope of the ledger is the same rule. | `tabarena/pipeline/elements/calibration.py::reads_order_only` |
| R-SCORE-5 | A method without validation gets no calibration, no decision rule, and no tuned or ensembled entry. A model of the leaderboard that runs without validation validates on a holdout where a decision rule can change the error (R-VAL-11). | `tabarena/pipeline/post.py::fit_post` |
| R-SCORE-6 | Nothing is scored through AutoGluon. `Split.score` scores the test rows. | `tabarena/run/item.py::run_item` |
| R-SCORE-7 | Probabilities are handed over, stored and scored as an array with one column per class in the order of `TaskInfo.classes`. Columns are read by position, so a method that gets named columns orders them by name first, and `Predictions` refuses a DataFrame of probabilities. | `tabarena/systems/_method.py::_in_class_order` |
| R-SCORE-8 | On a regression task whose target ships transformed (`target_transform` of the metric), a value prediction is held to the range of the train targets, widened by one span of that range on each side, on the scale the target ships on. The inverse of the transform then has a value for every finite prediction, so a method that predicts far outside gets a poor score and no invalid record. A prediction that is NaN or infinite is not moved and makes the record invalid, as on every other task. The validation predictions, the test prediction and the children's test predictions are held alike for every method, the task scorer a method calls inside its fit holds what it scores to the same range, and the record counts the values moved (`post_report["bounds"]`). A task scored as it ships, or by the order of the predictions alone, has no range. | `tabarena/pipeline/post.py::ValueBounds` |
| R-SCORE-9 | Wherever TabArena calls the task metric (inside a fit, for calibration and the decision rule, for the validation error, in the task scorer a system is handed, and in the selection of a simulated ensemble), TabArena's kernels compute it: ROC AUC with an exact radix sort in C++, log loss from the probability of the true class, RMSE with a fused C++ pass, each in numpy with a row weight. They give the task scorer's error to the rounding of a sum, and every other metric, a task scored per group, and a prediction they do not take go to the task scorer itself. The test error of a record stays `Split.score`. | `tabarena/metrics/task_scorer.py::fast_scorer` |
| R-SCORE-10 | The leaderboard applies calibration and the decision rule when it reads results, and the run fits neither (the config's `calibration` and `decision` are `None`). Its config names the elements every model gets (`post_hoc`: a threshold), and a `post-hoc` decision of the ledger names those of a line (a temperature for RandomForest, ExtraTrees, Linear and RealMLP), shown per line in `ROSTER.md`. Each is fitted on a record's stored validation predictions with the record's data seed and kept only where it lowers the error on validated rows it was not fitted on, as a run fits it, so the scores equal those of a run with the element. A record whose run fitted an element keeps its own, and a system gets none. | `tabarena/store/rescore.py::with_post` |

### Methods and elements

| Id | Rule | Held by |
|---|---|---|
| R-METHOD-1 | A method states everything about itself in one settings object on its class. | `tabarena/method/settings.py::MethodSettings` |
| R-METHOD-2 | Settings resolve in this order, lowest first: the defaults, the class, the `pipe.` keys of a config, a study override. | `tabarena/method/settings.py::settings_of` |
| R-METHOD-3 | A study override is an ablation under its own name and never replaces the headline entry of the method. | `tabarena/store/layout.py::study_arena` |
| R-METHOD-4 | An element is seeded by its seed argument alone, cannot tell which task it runs on, and has parameters that are constants or functions of size. | `tabarena/pipeline/checks.py::check_validation_splitter` |
| R-METHOD-5 | A system is a method that tunes, selects and ensembles inside one budget. It runs through `run_item` and writes the same record as a model. | `tabarena/method/system.py::SystemMethod` |
| R-METHOD-6 | A registered system of the legacy interface runs on the v0.2 path through one bridge, with the inputs that module lists. | `tabarena/systems/_method.py::system_method` |
| R-METHOD-7 | A method that does not take sample weights has the fit side of each inner fold resampled by them. | `tabarena/pipeline/elements/weighting.py::PassOrResample` |
| R-METHOD-8 | An entry with an element that is not the default carries a tag that names it (`validation: holdout`, `features.text: none`), read from its records, and `refit` when one refit predicted the test rows. A model is held against the pipeline of a model, a system against the one of a system, and an ensembled entry has the tags of its members. | `tabarena/pipeline/pipeline.py::departures` |
| R-METHOD-9 | A registered system is handed the task's own scorer as an option (`task_scorer`), next to the metric's name. Using it is the system's choice, and a system that optimises it reports `fit_metric_used = "task"`. | `tabarena/systems/_method.py::RegisteredSystem` |
| R-METHOD-10 | A method declares each Hub repository it reads with a commit (`weights` in its settings, `hub_weights` on a model class). `prepare` fetches the declared commits into the run mirror, and an item of a run with a mirror reads that cache with the Hub offline, so a library that asks for a file by name gets the declared commit. One mirror resolves a branch name of a repository to one commit; a method whose code names the commit in every read declares `refs=()`, and two commits of a repository then fit into one mirror. | `tabarena/method/weights.py::HubWeights` |
| R-METHOD-11 | Every registry model and registered system that fetches weights declares their commit. A declared commit is a commit (the Hub also serves the id of a tag, which a cache files under the commit) and holds every declared file; the `network` test checks both against the Hub. | `tests/tabarena/models/test_hub_weights.py::test_a_model_or_system_that_fetches_weights_declares_their_commit` |
| R-METHOD-12 | A library that keeps checkpoints in a folder of its own, outside the Hub cache, is declared with the environment variable that names the folder (`folder_env`). The mirror holds the declared files by name in `placed/<commit>/` of the repository's cache folder, and an item runs with the variable set to it. The library or the wrapper has to read the variable at load time: the TabPFN wrappers build the checkpoint path themselves, because tabpfn reads its variable once at import. | `tabarena/method/weights.py::folder_environment` |
| R-METHOD-13 | What a method declares about its computation is frozen per version: the settings that change a result (limits, seeds, refit, metric of the fit, weights), the seven pipeline elements with their parameters, its default config and a hash of its first 25 configs, in one history per method, under the method's registry name in the `frozen.json` of the model or system folder that registers it (`models/<key>/frozen.json`). A run may call a model by its display name and calls a system by the name of its config generator (`Linear`, `AutoGluon`), and every such name reads the history of the registry entry the run path finds by it. A method registered outside the registries under such a name keeps its own history. The class states the settings as they are, the last entry of the history is the current version, and every record states it as `method_version`. A declaration that differs from the last entry fails the test of the histories until a new version is frozen with a note of what changed, and an entry is never edited. Versions of elements and of settings count from the first release of results: until then both stay at version 1 and a change is written into the first entry (`freeze --before-release`). A changed method that is to stay next to the old one is a new class under a registry name of its own, and its history states the method and the version it was made from (`freeze <New> --derived-from <Old>`, `history.lineage`); a version the old history lacks and a circle of origins are reported by `check`. The history sees declarations and not code: a fix in a wrapper or a new pin of the package is frozen as a version by hand (`freeze <Method> --code-change --note ...`). Settings that name the method or say how a run is carried out (resources, priority, warm-up modules, cheap hyperparameters, forking, concurrency) are no version. The pipeline of an old version can be given to a plan as a study. | `tabarena/method/history.py::stale` |
| R-METHOD-14 | A model class states pipeline elements of its own as data, as it states its weights: `pipeline_elements`, a pipeline element name to the reference of an element, and the other elements are the defaults. A method whose cost grows with the classes of a task bounds its rows for such tasks only (`StratifiedSubsample(max_rows=..., above_classes=...)`): a task at or below the number gets the rows Data Foundry drew, the same as every other method. `StratifiedSubsample` (v2) draws within the rows Data Foundry drew, with Data Foundry's sampler and the task's structure (newest year, whole groups, whole time values, classes); the feature steps are fitted on Data Foundry's rows and the model on the subsample, so a capped fit reads the cache entries every method reads (`tabarena/pipeline/elements/sampler.py::feature_rows`). A record states the size rule `sample_bound` where the sampler of its method gave fewer rows than Data Foundry drew, and the row of that split carries the tag `sample bound`. | `tabarena/method/settings.py::declared_pipeline` |

### Tuning

| Id | Rule | Held by |
|---|---|---|
| R-TUNE-1 | Every split of every task runs the same prefix of configs, as many as the run's roster names for the method. On the leaderboard that is the config count a decision of the ledger gave the entrant, 1 until one did (R-ARENA-13). A model without a search space runs config 0. | `tabarena/contexts/tabarena_v0pt2/arena/config.py::TabArenaV0pt2Alpha` |
| R-TUNE-2 | Two tuned views come from the same records: a fixed number of configs, and a fixed time per dataset that uses the configs of the prefix in order. | `tabarena/contexts/tabarena_v0pt2/tuning.py::tune` |
| R-TUNE-3 | The time view charges every second on the method's clock, and a config that hit a deadline is charged the full deadline. | `tabarena/store/source.py::charged_seconds` |
| R-TUNE-4 | A custom tuning algorithm is a system. | `tabarena/method/system.py::SystemMethod` |
| R-TUNE-5 | A config-system is a portfolio of configs that stands for the search of a model. It runs the first configs of its portfolio like a model, the arena's count, and has one entry on a leaderboard: the ensemble over them, with the kind of a system. Its default and its tuned config are no entries. | `tabarena/method/registry.py::MethodEntry` |

### Certify

| Id | Rule | Held by |
|---|---|---|
| R-CERT-1 | A method is checked once per version before it runs. The benchmark itself runs only assertions that cost nothing. | `tabarena/certify/run.py::certify` |
| R-CERT-2 | A plan refuses a method without a certificate that holds, unless a reason is given, and the batch records that reason. | `tabarena/contexts/tabarena_v0pt2/context.py::CertificateError` |
| R-CERT-3 | The key of a certificate changes when anything it covers changes: the method's code and settings, the pinned files it fetches, the version of certify. | `tabarena/certify/certificate.py::key_of` |
| R-CERT-4 | Gates fail a certificate. Properties are recorded and never block. | `tabarena/certify/checks.py::CHECKS` |
| R-CERT-5 | Comparisons are held against the method's own run-to-run noise, never against a hash of a fitted model. A check that finds a change beyond the distance of two identical runs measures the noise on four before the change counts, since a search under a time limit ends at another point in each run. | `tabarena/certify/probe.py::moved` |
| R-CERT-6 | The `pinned_files` gate fails a method that reads a Hub file of a repository or commit it does not declare, or through a branch name of a repository it does not declare. The note names the declaration that is missing. | `tabarena/certify/checks.py::pinned_files` |
| R-CERT-7 | A certificate lets a method be scheduled only when it holds every gate of the tier and none is failing. A run of some checks (`--only`) writes results and passes no tier. | `tabarena/certify/certificate.py::valid_certificate` |
| R-CERT-8 | Certify runs on no schedule. `tabflow certify` runs it here or on a machine a backend starts, keeps the certificates in the run store, and `--collect` copies them to where a plan reads them. | `tabflow/cli.py::_certify` |
| R-CERT-9 | A machine that certifies reads the datasets of a release from a mirror that is sent along: for the contamination tier every task of the release with numeric and categorical features only, or the ones `--datasets` names. | `tabflow/cli.py::_mirrored_datasets` |
| R-CERT-10 | A probe run of a system has two minutes of fit budget, and one of a model an hour as a cap. A system searches for as long as its budget lasts, and the checks read what a run does, never how good it is. `--fit-budget` gives a system that needs longer more. | `tabarena/certify/probe.py::SYSTEM_FIT_S` |

### Storage

| Id | Rule | Held by |
|---|---|---|
| R-STORE-1 | Every upload goes to a new prefix with its own upload id, and no key is written twice. | `tabarena/store/r2.py::put_if_absent` |
| R-STORE-2 | A prefix with a manifest is a complete upload, and the manifest is written last. | `tabarena/store/r2.py::upload` |
| R-STORE-3 | A reader checks what it reads against the hashes of the manifest. | `tabarena/store/result_store.py::mismatches` |
| R-STORE-4 | The bucket lock, the two tokens and the delete alert are settings of the bucket. They are decided and not yet applied to the real bucket. | `tabarena/store/r2.py::lock_rules` |
| R-STORE-5 | A folder can stand for the bucket. The same upload writes it under the same write-once rule, so a run is verified and evaluated in a folder before anything is written to R2. | `tabarena/store/folder.py::folder_bucket` |
| R-STORE-6 | Results are read for a release. A record counts when it is of the dataset build the release holds (the same fit key), with scores under the release's scorer (the same score fingerprint): the stored ones, or the ones a rescore of the upload wrote. Any other record is no record of its planned item. | `tabarena/store/source.py::for_release` |
| R-STORE-7 | A study is a plan that departs from the arena: other settings of a method, another budget policy, a seed replicate other than 0. It needs a name, its items and records state the name, and its results are stored under `<arena>.study/<name>`, beside the leaderboard results of the method and never as their live upload. | `tabarena/store/layout.py::study_arena` |
| R-STORE-8 | A study the arena names carries its change and the tasks it runs on, so a plan needs the name alone. A task on which the change changes nothing is not planned. An item stores the elements of a study override as references. | `tabarena/contexts/tabarena_v0pt2/studies.py::STUDY_PLANS` |
| R-STORE-9 | A study may name a budget policy, a subset, a config count and a sample of the test side of its own (`SampledTest`: drawn from the role keys of the test side with the data seed, without a label, the same rows for every method, stated in the record and drawn again by whatever verifies it; the leaderboard predicts every test row). An item with a sample belongs to a study and to seed replicate 0, a leaderboard record that states a sample is not packed and is a mismatch when verified, a rerun keeps the sample of its run, a sample that cannot be scored (one class left) fails its item, and an evaluation, or a study read next to the leaderboard, refuses records that scored other test rows of a split. A plan of the study takes them unless the caller names others, and its results are evaluated under them (`TabArenaV0pt2Context.of_study`), so a record is held against the deadline it ran under. `smoke` is such a study: every stage once on the first split of every task, on at most 10,000 train rows and as many test rows and under a short budget (R-FAIL-10). | `tabarena/contexts/tabarena_v0pt2/studies.py::StudyPlan` |
| R-STORE-10 | Shipping into a run store leaves alone what the store holds: an archive of a checkout is named by its content, a file is written only when its content differs, and a file of the mirror only when the store lacks it or its sha256 is another than the one it was shipped with (`shipped/mirror.files.json`), whatever its time says. Launches with one mirror into one run are therefore safe while the machines of an earlier one copy these files, and the locks and bookkeeping of a Hub download stay home. The setup of a machine tries a read from the store and a call of the package manager again (`SETUP_TRIES`), because a new machine holds the lock of its package manager for its first minutes and an object that is written again cannot be read for a moment. | `tabflow/ship.py::ship` |
| R-STORE-11 | A run mirror is filled for one batch (`tabflow prepare`): its tasks, the weights its methods declare, and the feature cache entries its items read. A launch reads the mirror it is given before it starts a machine and refuses one that lacks a task or declared weights of its items, because on the machine every such item would fail after the setup. Several methods may declare one commit of a repository with other files each, and one mirror holds the fetch of all of them. | `tabarena/run/item.py::mirror_lacks` |
| R-STORE-12 | An upload writes the reference file (labels and role columns) of every split of its results that the bucket lacks, because tuned and ensembled entries score against them; a default entry is the score its record states. An evaluation checks the reference files of the splits its tuned entries score before it computes any entry. | `tabarena/store/r2.py::upload_split_references` |
| R-STORE-13 | A private Hugging Face storage bucket can stand for the bucket, with the same keys and the same commands (`--hub <namespace>/<name>` in place of `--bucket`). The Hub has no conditional write and no object lock, so the client keeps the write-once rule there: an upload compares every key with the bucket before its first write and stops when one holds other bytes, and the pointer of a method is the one key it replaces. A file is compared by its size and its Xet hash, which the client computes from the local file. `pull` copies the pointers, the manifests and the record tiers of the live uploads into a folder that reads as the bucket (R-STORE-5), which is all the default entries of a leaderboard need. R2 with its lock (R-STORE-4) stays the store of record. | `tabarena/store/hub.py::HubBucket` |
| R-STORE-14 | Calibration and the decision rule a read applies (R-SCORE-10) are fitted once per record. `pack --post-hoc PLACE=ELEMENT` writes their scores and fitted states per dataset build into the upload, under `posthoc/<key>/`, where the key is a hash of the references (id, version, parameters) of the elements; the manifest lists the files, so an upload carries them. A read takes the file whose key is that of the method's elements and fits nothing. A read whose elements have no file, such as an upload of an older pack, fits them and keeps the file in the store's cache, never in the store; the next pack of the method writes it into its upload. Nothing else of an upload changes. | `tabarena/store/post_hoc.py::post_key` |

### Arenas

| Id | Rule | Held by |
|---|---|---|
| R-ARENA-1 | The v0.2 run path and the code that only the legacy arenas need do not import each other. The converter of hosted legacy results is the one exception. | `tests/integration/test_import_contract.py::test_import_linter_keeps_both_contracts` |
| R-ARENA-2 | Legacy results never enter a v0.2 aggregate, and the legacy arenas keep their seeds and their protocol. The two are read together in one place, the bridge panel, which compares the order of methods and no error. | `tabarena/contexts/tabarena_v0pt2/bridge.py::bridge_panel` |
| R-ARENA-3 | An Elo is valid within one release. A leaderboard anchors it: the first reference entry has 1,000 on every leaderboard that holds it. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::Evaluation` |
| R-ARENA-4 | The leaderboard is on the core subset (R-ARENA-10), and so is every new entrant and study. The full set is run by the core roster only, which is what the core split counts are computed from. Lite, the first split of every task, is for pilots and smoke runs and is no official protocol. | `tabarena/contexts/tabarena_v0pt2/subsets.py::SUBSETS` |
| R-ARENA-5 | The website output of v0.2 is one table per entrant pool and dataset filter in the folder layout of the BeyondArena tab, with the pages the Space embeds packed into `pages.sqlite`. A table is of one tuning view: the default, the tuned and the ensembled entry of every method. | `tabarena/contexts/tabarena_v0pt2/website/leaderboard.py::write_website_grid` |
| R-ARENA-6 | A website row computed on a part of the datasets of its table says so in its name, and the table page marks it. | `tabarena/website/website_format.py::partial_tag` |
| R-ARENA-7 | A tuning trajectory is the ensembled entry of a method over config counts, from its default to the count it runs. Its Elo is on one leaderboard of every point. | `tabarena/contexts/tabarena_v0pt2/website/pages.py::trajectory_points` |
| R-ARENA-8 | The overview figures of an entrant pool have one column for its unfiltered table and one per table with a single filter on the split, the size or the features. A model is in the family its registry entry states, and a system is drawn once, as its strongest entry. | `tabarena/contexts/tabarena_v0pt2/website/pages.py::overview_frame` |
| R-ARENA-9 | A dataset is shared by a legacy arena and v0.2 when an alias says so or when its two names are equal apart from case, punctuation and the build id at the end of a BeyondArena name. On a shared dataset the bridge panel ranks the methods that have a value in both arenas, within each arena. | `tabarena/contexts/tabarena_v0pt2/bridge.py::shared_datasets` |
| R-ARENA-10 | The core subset keeps the first splits of every dataset, ordered by repeat and fold, as many as its committed count. A count comes from a full run of the ledger's core roster (R-ARENA-12) at the config's settings (the default config, the default pipeline) on every split of the dataset with no imputed cell: the dataset keeps at least 3 splits and adds one while it removes at least the config's price of the variance of its mean rank per machine hour (BeyondArena's core2k allocation, per dataset), rounded up to whole repeats. A new dataset adds its count and leaves the others; no total is fixed. | `tabarena/contexts/tabarena_v0pt2/core.py::CoreRule` |
| R-ARENA-11 | Every method of the arena is an entrant of its ledger: a registry method at one version of its history with its validation, named `<method>@<day it was defined>`. What it changes is the difference to its parent and is not in its name. Entrants that share a root are a line. A method's history ends with a version that an entrant runs, so a newly frozen version is a new entrant. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Entrant` |
| R-ARENA-12 | The core roster is the entrants the core split counts are computed from, each at its default config on every split of a dataset. A new model does not join it. Another core roster is a decision of its own, after which every count is computed again. | `tabarena/contexts/tabarena_v0pt2/arena/ledger.py::CORE_ROSTER` |
| R-ARENA-13 | Running under the protocol and being on the leaderboard are two things. A run of the ledger plans entrants on a subset. Only a decision of the ledger changes the leaderboard: it admits entrants to the view of their line, chooses the one entrant that is the row of its line, sets the configs an entrant has there, or retires it. An entrant is ready for a decision when it is complete on the leaderboard's subset with no excluded item, so it has no imputed cell. The entrant with the highest Elo of its line is the recommendation, and a maintainer decides every time; no rule or program does. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Decision` |
| R-ARENA-14 | A new dataset first gets a `datasets` run of the core roster on every split of it, then its core split count, then every admitted entrant on its core splits. The release of the config moves to the one that holds it once every chosen entrant is complete there. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Run` |
| R-ARENA-15 | `ROSTER.md` is written from the ledger and the histories of its methods and is never edited by hand. The state of an entrant (the splits it has records on, its excluded items, the versions its records state) is read from the result store and written nowhere. Records that state an earlier version of the entrant's method count as the entrant's: a version that changed the fallback steps ran only the items that failed before it. `ledger status` lists how many there are. | `tabarena/contexts/tabarena_v0pt2/ledger/report.py::roster_page` |
| R-ARENA-16 | The first entrant of a method holds the method's own keys in the result store. Every later entrant of the method stores its results under the name of the one run that holds it, so a candidate never overwrites what the leaderboard shows and a decision moves no result. The leaderboard is read through the ledger, which reads each entrant where its results are. | `tabarena/contexts/tabarena_v0pt2/ledger/read.py::Reader` |
| R-ARENA-17 | An entrant that differs from its parent on a part of the datasets states that part as its scope, a rule over tasks, and runs there alone. Outside its scope its results are its parent's. That is allowed when both are one version of the method and the entrant's errors on the probe datasets of its run, which are outside the scope, equal its parent's. An entrant that fails this is held against its parent on its scope alone, or runs on every dataset without a scope. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Scope` |
| R-ARENA-18 | The evidence of a decision on an entrant is its comparison: the leaderboard with the entrant in place of the chosen entrant of its line, so two entrants of a line never compete. The entrant whose best entry has the higher Elo is the recommendation. A maintainer decides every time and writes the decision into the ledger with the numbers; no program writes one. | `tabarena/contexts/tabarena_v0pt2/ledger/read.py::Comparison` |
| R-ARENA-19 | The ledger states what holds now and stays short; git keeps how it got there. One run per question: a run that grows (more splits, datasets or configs) keeps its entry and its name, and its `subset`, `datasets` or `configs` are edited, never a second run for the rest. One decision per call: what was decided at one time on the same entrants and evidence is one entry with several actions. An entry that another one covers is removed. The config, the ledger and the files written from them are together in `contexts/tabarena_v0pt2/arena/`, apart from the code that reads them. | `tabarena/contexts/tabarena_v0pt2/arena/ledger.py::LEDGER` |
| R-ARENA-20 | A dataset subset is a part of the datasets by a rule over their facts (binary tasks, temporal splits with a gap, tasks with a text column), with its threshold in the rule and never a list of names, so a new dataset joins its subsets by itself. It is the same datasets for every method: a model's own encoder or row limit moves none. The facts are what the release declares, the width after the config's feature steps, and what the rows show; they are committed per release (`arena/dataset_facts.json`), written by `python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets --measure` and checked against the release with `--check`. Each subset has a leaderboard of its own, anchored like the main one (R-ARENA-3), from 10 datasets on; one below that stays listed and needs data. Keys are `<section>-<level>`, and the crosses are a short stated list (the two size limits with the split kind and the task type). This is another thing than the run subsets `full`, `core` and `lite` (R-ARENA-4), which say which splits run. | `tabarena/contexts/tabarena_v0pt2/arena/dataset_subsets.py::DATASET_SUBSETS` |
| R-ARENA-21 | The calibration and the decision rule a line is read with are a decision of the ledger (`post-hoc`), on the evidence of a study that fitted them in the run, for every entrant of the line. A run of the ledger with a scope (`Run.scope`) and entrants without one reruns the items a change of the protocol changes, under the methods' own keys, such as `decision-holdout` for the models without validation on the threshold scope (R-VAL-11). | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::POST_PLACES` |

## Glossary

| Term | Meaning |
|---|---|
| Work item | One config of one method on one outer split, with its budget. |
| Outer split | A train and test side that the release ships, named by repeat and fold. |
| Inner split | The folds a method validates on inside the train side. TabArena builds them. |
| Element | A replaceable stage of the pipeline: sampler, inner splits, final model, feature steps, weighting, calibration, decision rule. |
| Record | What a finished item writes: its key, seeds, times, scores, hashes and what the method reported. |
| Failure record | What a failed item leaves: the stage, the exit cause and the evidence. |
| `fit_key` | The fingerprint of everything a fit sees. Records and prediction files are keyed by it. |
| `task_fp` | `fit_key` plus what only the scorer reads. It keys a leaderboard cell. |
| Release | An immutable manifest of datasets with their fingerprints and file hashes. |
| Mirror | A local copy of the tasks and the feature cache entries of a batch, prepared once, from which every item reads. |
| Certificate | The result of certify for one method version, looked up by a key over everything it covers. |
| Gate, property | A check that fails a certificate, and a check that is only recorded. |
| Study | A plan that differs from the leaderboard in an element, a seed replicate or a budget policy. Its results carry its name. |
| Entrant | A method as it enters the arena: a registry method at one version of its history, with its validation and the other pipeline elements it replaces (R-ARENA-11). |
| Line | The entrants that share a root through their parents. A leaderboard has one row per line, its chosen entrant. |
| Ledger | The entrants of the arena, the runs under its protocol and the decisions on its leaderboard, in `arena/ledger.py`, next to the config (`arena/config.py`). |
| Core roster | The entrants the core split counts are computed from (R-ARENA-12). |
| Scope | A part of the datasets, by a rule over tasks, that an entrant differs from its parent on (R-ARENA-17). |
| Dataset subset | A part of the datasets, by a rule over their facts, that a leaderboard is also read on (R-ARENA-20). A scope is the part an entrant runs on; a run subset (`full`, `core`, `lite`) is the splits that run. |
| Post-hoc elements | The calibration and the decision rule the leaderboard fits on stored validation predictions when it reads results, in place of the run (R-SCORE-10). |
| Probe | A dataset outside the scope of a run's entrants that the run is on as well, to show the entrants change nothing there. |
| Triage | Grouping failure records by signature and deciding, per group, a class and a fix. |
| Bridge panel | A few reference methods run under the legacy protocol and under v0.2 on the shared datasets. Each arena ranks them per dataset, and the share of method pairs both order the same way is the published statement on comparability (R-ARENA-9). |
| Working value | A number the code uses today that the pilot may change before the freeze. |

## Decisions

Each row is a decision of the design board with the id it has there.

| Id | Decided |
|---|---|
| D1, D40, D41, D44 | Budgets are a policy with settable values: the size formula, the predict limit, the system multiple, optional caps per part. The values are chosen after the pilot. |
| D3 | 25 configs for every task, for now. |
| D4 | Early stopping on the validation fold. The types carry a third row set per fold for the ablation. |
| D5 | Custom samplers are allowed and tagged. Every element is seeded and general. |
| D6 | One fixed default encoder per kind for SMILES and spectra, ported into TabArena. |
| D7 | The task metric is available inside every fit. A deviance metric names its objective. |
| D8 | A metric without an optimum gets a reference value where one exists, and the negated score otherwise. |
| D9, D32 | Outer splits ship in the container. Inner splits are TabArena code, and every method builds and reports its own validation. |
| D11 | The sandbox seam stays in `run_item`. The sandbox is built when an agent benchmark needs it. |
| D13 | A v0.1-like view and further subsets are defined after the reference panel. |
| D14 | Licences are not managed in v0.2. |
| D18 | Imputation uses the random forest default for now. |
| D19, D21 | A maintainer signs off "unfixable" and decides per fix what is rerun. |
| D24 | A remote call that fits and predicts at once is allowed and tagged. |
| D25 | The interactive explorers stay in the website code. |
| D30, D49 | One settings object on the model or system class. AutoGluon's base class reads it, and TabArena adds the fields only the benchmark reads. |
| D31, Q10 | Temporal validation: blocked folds. The maintainer's note on Q10 (2026-12-07): the default ignores the gap for now, as BeyondArena's folds never had one. Forward windows, keeping the gap and the entity rule are ablations. |
| D33 | A cached feature step is charged its stored seconds. |
| D34 | The feature cache is its own Hugging Face dataset repo. |
| D35, D42 | A certificate is required for the gates, with a recorded override. Certify checks validity only (the fast tier, GPU models on the benchmark's card); time limits, memory and prediction speed are enforced and recorded by the run itself. |
| D36 | R2: bucket lock, two tokens, conditional writes, a delete alert, and a second copy of the small tiers. |
| D37, D38, D39 | A hash of labels and rows in every record and the arrays once per split. Each repeat's own out-of-fold predictions. A holdout view can be built from a bag's stored arrays later. |
| D43, D48 | One root seed per dataset, stored by Data Foundry. The refit has its own seed when the bag children vary theirs; a method that keeps one seed for its children keeps it for the refit (`Seeds.final`). |
| D45, D47 | Rare classes: the data stays as it is, and by default the rows of a class with one row or one group are dropped. |
| D46 | Ray starts in every item that fits folds in parallel, as today. |
| Q3 | Every system gets the task scorer as an option. Whether and how it uses the scorer is the system's own matter, and results are not marked for it. |
| Q4 | Certify runs on no schedule. It runs when a certificate is missing or stale (a plan refuses a method without one) and before a release. |
| Q5 | Weights are pinned by declaration: the method names repository and commit, `prepare` fetches them, items run with the Hub offline, and certify fails an undeclared read. |
| Q6 | The warm-up gets the problem type and runs the registry's dummy fit, so fit times compare with the legacy arenas. |

## Open until the freeze

- The constants of the budget policy, the machines and the GPU size (R-TIME-5).
- The reference chain and the share of imputed cells allowed in the headline (R-FAIL-5).
- The config count for small tasks (R-TUNE-1).
- The rule for rare classes per model and tuning case (R-VAL-3).
- The views of the leaderboard (R-ARENA-4), and the view of a line on the website (the table exists, `ledger line`; no page shows it yet).
- Scopes of single splits, for a change to a fallback step.
