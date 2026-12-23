# Data access, tasks and releases

What a method may see, and where the tasks come from. The index of all groups is in [SKILL.md](../SKILL.md).

## Data access

| Id | Rule | Held by |
|---|---|---|
| R-ACCESS-1 | Test labels are read in one place, `Split.score`. | `tests/tabarena/run/test_item.py::test_access_order` |
| R-ACCESS-2 | Test rows are read after `fit` has returned, and they go only to `predict`. | `tabarena/run/item.py::run_item` |
| R-ACCESS-3 | A method receives `TrainData`, a `FitContext` and later `TestData`. It never holds the split or the task, and `TaskInfo` names no dataset. | `tabarena/method/context.py::FitContext` |
| R-ACCESS-4 | A prediction depends on the train data and its own row, not on the other test rows. Certify's gate `predicts_rows_jointly` fails a method that moves by more than the tolerance for rounding, except where the grouping context of the task is `all_rows`. | `tabarena/certify/checks.py::joint_prediction` |
| R-ACCESS-5 | A method's predictions do not move when the test labels are shuffled, beyond its own run-to-run noise. | `tabarena/certify/checks.py::ignores_test_labels` |
| R-ACCESS-6 | A method never keys behaviour on a dataset's identity. Certify fits on copies with renamed and permuted columns and records a method that reads column names. | `tabarena/certify/checks.py::column_names` |
| R-ACCESS-7 | A fit and a predict call a host on another machine only when the method states `remote=True`, as an API method does. Downloads belong in the warm-up, and no phase calls a host that serves public datasets. | `tabarena/certify/checks.py::called_hosts` |
| R-ACCESS-8 | A pretrained model does not predict the test rows of a release better in their published column order than in another one. The `contamination` tier of certify asks this on the numeric and categorical tasks of a release, and every new pretrained model needs it before a decision puts it on the leaderboard. | `tabarena/certify/checks.py::contamination` |
| R-ACCESS-9 | A text encoder gets a memory test before other methods run with it: its language model continues text cells of a dataset, and reciting them more often after the real row than after one with changed words or with the columns of another row means that it has seen the table. | `tabarena/tools/audit_encoder_memory.py::audit_encoder_memory` |
| R-ACCESS-10 | A leak finding is written into the report of the arena next to the training-data flag (R-ARENA-26). A maintainer decides what follows; a finding removes no method by itself. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Decision` |

## Tasks and releases

| Id | Rule | Held by |
|---|---|---|
| R-TASK-1 | The outer splits, the metric, the column roles and the root seed are data of the Data Foundry release. TabArena has no task class of its own. | `tabarena/run/item.py::open_split` |
| R-TASK-2 | `fit_key` names what a fit sees and keys records and prediction files. A change that only the scorer reads is a rescore and moves no file. | `tabarena/store/rescore.py::write_rescored` |
| R-TASK-3 | A run reads its task and its feature cache entries from a mirror that was prepared once for the batch. An item downloads nothing. | `tabarena/run/item.py::stage` |
| R-TASK-4 | The scorer comes from the task's metric spec. An unknown metric is an error and is never replaced by another one. | `tabarena/pipeline/post.py::validation_error` |
| R-TASK-5 | The row budget of a task is a hard cap for every sampler. | `tabarena/pipeline/checks.py::check_row_sampler` |
| R-TASK-6 | The costly feature steps of a batch are computed once per step, task and split (`tabflow features`), on the kind of machine the items run on, and stored with their seconds in a cache apart from every release. An existing entry is neither computed nor written again. | `tabarena/run/item.py::build_features` |
| R-TASK-7 | A leaderboard run and a smoke run are launched with `--require-features`: a cached step without an entry fails the item in place of being computed on its machine, so every method reads the same columns with the same seconds. | `tabarena/pipeline/feature_cache.py::FeatureCache` |
