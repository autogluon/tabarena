# The arena: splits, subsets, ledger and website

The ledger states what a person decided. What was measured is read from the result store. The path for a better
pipeline step has rules of its own in [updates.md](updates.md).

## Leaderboard and website

| Id | Rule | Held by |
|---|---|---|
| R-ARENA-1 | The v0.2 run path and the code that only the legacy arenas need do not import each other, except in the converter of hosted legacy results. | `tests/integration/test_import_contract.py::test_import_linter_keeps_both_contracts` |
| R-ARENA-2 | Legacy results never enter a v0.2 aggregate. The bridge panel reads both and compares the order of methods, never their errors. | `tabarena/contexts/tabarena_v0pt2/bridge.py::bridge_panel` |
| R-ARENA-3 | An Elo is valid within one release. The first entry of `config.rating.reference` has `config.rating.anchor_elo` on every leaderboard that holds it. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::Evaluation` |
| R-ARENA-4 | The leaderboard, every new entrant and every study are on the splits `config.splits` names, which is `core`. `full` is for the core roster, and `lite`, the first split of every task, is for pilots and is not published. | `tabarena/contexts/tabarena_v0pt2/splits.py::SPLIT_SETS` |
| R-ARENA-5 | The website output is one table per entrant pool and dataset filter, in the folder layout of the BeyondArena tab. | `tabarena/contexts/tabarena_v0pt2/website/leaderboard.py::write_website_grid` |
| R-ARENA-6 | A website row computed on a part of the datasets of its table says so in its name. | `tabarena/website/website_format.py::partial_tag` |
| R-ARENA-7 | A tuning trajectory is the ensembled entry of a method over config counts, with every point on one leaderboard. | `tabarena/contexts/tabarena_v0pt2/website/pages.py::trajectory_points` |
| R-ARENA-8 | The overview figures have one column for the unfiltered table and one per single filter. A system is drawn once, as its strongest entry. | `tabarena/contexts/tabarena_v0pt2/website/pages.py::overview_frame` |
| R-ARENA-9 | A dataset is shared by a legacy arena and v0.2 when an alias says so or when its two names are equal apart from case, punctuation and build id. | `tabarena/contexts/tabarena_v0pt2/bridge.py::shared_datasets` |

## Splits, subsets and scopes

| Id | Rule | Held by |
|---|---|---|
| R-ARENA-10 | `core` keeps the first splits of every dataset, as many as its committed count. A count comes from a run of the core roster on every split of the dataset with no imputed cell, by the rule in `config.core`. | `tabarena/contexts/tabarena_v0pt2/core.py::CoreRule` |
| R-ARENA-12 | The core roster is the entrants the core split counts are computed from. A new model does not join it, and another core roster is a decision after which every count is computed again. | `tabarena/contexts/tabarena_v0pt2/arena/ledger.py::CORE_ROSTER` |
| R-ARENA-14 | A new dataset gets a `datasets` run of the core roster on every split, then its core count, then every admitted entrant on its core splits. `config.release` moves once every chosen entrant is complete there. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Run` |
| R-ARENA-17 | The scope of an entrant is the subset the elements it replaces act on (`Ledger.scope_of`); nobody picks it by hand. The entrant runs there alone, and outside it its results are its parent's, which needs both to be one version of the method. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Ledger` |
| R-ARENA-20 | A dataset subset is a rule over the facts of the datasets with its threshold in the rule, never a list of names, and holds the same datasets for every method. It has a leaderboard of its own from `official_at` datasets on, except subsets that only say what a step can change (`can-calibrate`, `can-threshold`). | `tabarena/contexts/tabarena_v0pt2/arena/dataset_subsets.py::DATASET_SUBSETS` |

## Entrants, runs and decisions

| Id | Rule | Held by |
|---|---|---|
| R-ARENA-11 | Every method of the arena is an entrant of the ledger: a registry method at one version with its validation, named `<method>@<day it was defined>`. What it changes is the difference to its parent, and entrants that share a root are a line. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Entrant` |
| R-ARENA-13 | Only a decision changes the leaderboard: it admits entrants to their line, chooses the one that is its row, sets a config count, shows a second row, or retires. An entrant is ready when it is complete on `config.splits` with no imputed cell, and a maintainer decides every time. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Decision` |
| R-ARENA-15 | `ROSTER.md` is written from the ledger and the histories and is never edited by hand. The state of an entrant is read from the result store and written nowhere. | `tabarena/contexts/tabarena_v0pt2/ledger/report.py::roster_page` |
| R-ARENA-16 | The first entrant of a method holds the method's own keys in the result store. Every later one stores its results under the name of its run, so a candidate overwrites nothing and a decision moves no result. | `tabarena/contexts/tabarena_v0pt2/ledger/read.py::Reader` |
| R-ARENA-18 | The evidence of a decision on an entrant is its comparison: the leaderboard with the entrant in place of the chosen one of its line, so two entrants of a line never compete. The higher Elo is the recommendation. | `tabarena/contexts/tabarena_v0pt2/ledger/read.py::Comparison` |
| R-ARENA-19 | The ledger states what holds now and stays short; git keeps the history. One run per question, which grows by editing its entry, and one decision per call, with several actions if needed. | `tabarena/contexts/tabarena_v0pt2/arena/ledger.py::LEDGER` |
| R-ARENA-21 | The calibration and the decision rule a line is read with are a `post-hoc` decision on the evidence of a study. A run with a scope of its own reruns the items a change of the protocol changes, under the methods' own keys. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::POST_PLACES` |
| R-ARENA-22 | A run states its question and, once maintainers have read its results, its answer with the numbers. A decision that follows from an answered run names the run, so the numbers are written once. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Answer` |
| R-ARENA-23 | A rerun, or a run of a new version, starts each dataset at the fallback step its earlier run needed there. Starting lower is a person's call, asked for by the agent and given with a reason. | `tabarena/run/fallback_carry.py::carried_steps` |

## Submissions and disclosure

| Id | Rule | Held by |
|---|---|---|
| R-ARENA-24 | An entrant states a pick for every step with more than one accepted option (`Entrant.picks`): today the text encoder, the inner validation, the threshold, the temperature and the ensemble. The agent proposes, the submitter or a maintainer picks, and a submitter may propose a new step, which then takes the path of R-UPDATE-1. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Entrant` |
| R-ARENA-25 | One submission is accepted at a time, with its steps picked. Finding the best version is the submitter's work, and anything beyond that is decided case by case. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Entrant` |
| R-ARENA-26 | Every pretrained model and encoder states whether it was trained on real data, yes or no, with a source (`training_data`); without a source the answer is yes. An entrant is flagged when its model or any element of its pipeline is. | `tabarena/utils/training_data.py::TrainingData` |
| R-ARENA-27 | What a reader has to know about the results (fallback steps used, the training-data flag, leak findings, what is not in the reported time) is in `arena/REPORT.md`, written by `ledger report` and not by hand. It is not on the website. | `tabarena/contexts/tabarena_v0pt2/ledger/disclosure.py::report_page` |
| R-ARENA-28 | An open question is an entry of the ledger with what holds now, a state (next, later or parked) and what would reopen it. A maintainer sets the state, and a run answers it. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Question` |
