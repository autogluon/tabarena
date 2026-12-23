# The roster of TabArena-v0.2

Written by `python -P -m tabarena.contexts.tabarena_v0pt2.ledger write` from the ledger
(`ledger.py` next to this file) and the histories of its methods (`frozen.json` in each model folder).
Change those and write this file again; a test fails while it differs.

The leaderboard is the chosen entrant of every line on the `core` splits of `TabArena-v0.2-dev-hub@2026.12.0-rc8`.
An entrant is a method at one version of its history, named by the method and the day it was defined.

## On the leaderboard

Version is the method's version and the day it was frozen. A model without validation gets the one after
the semicolon on threshold tasks (binary, metric on labels), so that a decision rule has rows to be fitted on.
Post-hoc is the calibration and the decision rule of its results: fitted in the run, or fitted on the
stored validation predictions when the results are read, each kept where it lowers the validation error.
Configs are those on the leaderboard, of those the version froze. Fallback steps are the steps an item
takes after it ran out of memory or time.

| Line | Entrant | Version | Kind | Machine | Validation | Post-hoc | Configs | Fallback steps | Limits |
|---|---|---|---|---|---|---|---|---|---|
| Causilo-1.5 | Causilo-1.5@2026-12-21b | 1 (2026-12-17) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | FeatureSteps in the run, Threshold on read | 1 of 2 | 2 | none |
| Kumo-Tabular | Kumo-Tabular@2026-12-23 | 2 (2026-12-18) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | FeatureSteps in the run, Threshold on read | 1 of 2 | 4 | none |
| Kumo-Tabular-Medium | Kumo-Tabular-Medium@2026-12-23 | 2 (2026-12-18) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | FeatureSteps in the run, Threshold on read | 1 of 2 | 5 | none |
| TabPFN-3.5 | TabPFN-3.5@2026-12-17 | 1 (2026-12-17) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | Threshold on read | 1 of 2 | 0 | classes ≤ 160 |
| Seldon | Seldon@2026-12-17 | 1 (2026-12-17) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | Threshold on read | 1 of 2 | 0 | none |
| LimiX-2-1016 | LimiX-2-1016@2026-12-18 | 2 (2026-12-18) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | Threshold on read | 1 of 2 | 2 | none |
| Causilo | Causilo@2026-12-19 | 2 (2026-12-19) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | Threshold on read | 1 of 2 | 2 | none |
| Kumo-Tabular-Small | Kumo-Tabular-Small@2026-12-23 | 2 (2026-12-18) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | FeatureSteps in the run, Threshold on read | 1 of 2 | 5 | none |
| TabPFN-3.5-Fast | TabPFN-3.5-Fast@2026-12-17 | 1 (2026-12-17) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | Threshold on read | 1 of 2 | 0 | classes ≤ 160 |
| Seldon-Mini | Seldon-Mini@2026-12-23 | 1 (2026-12-17) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | FeatureSteps in the run, Threshold on read | 1 of 2 | 0 | none |
| LightPFN-2 | LightPFN-2@2026-12-23 | 1 (2026-12-17) | model | GPU | none, one fit; Holdout 0.2 on threshold tasks | FeatureSteps in the run, Threshold on read | 1 of 2 | 2 | none |
| KNN | KNN@2026-12-23 | 2 (2026-12-23) | model | CPU | none, one fit; Holdout 0.2 on threshold tasks | FeatureSteps in the run, Threshold on read | 1 of 25 | 0 | none |
| XGBoost | XGBoost@2026-12-18 | 3 (2026-12-18) | model | CPU | 5 folds | Threshold on read | 1 of 25 | 4 | none |
| Linear | Linear@2026-12-18 | 3 (2026-12-18) | model | CPU | 5 folds | Temperature on read, Threshold on read | 1 of 25 | 3 | none |
| RandomForest | RandomForest@2026-12-18 | 3 (2026-12-18) | model | CPU | 5 folds | Temperature on read, Threshold on read | 1 of 25 | 4 | none |
| ExtraTrees | ExtraTrees@2026-12-18 | 3 (2026-12-18) | model | CPU | 5 folds | Temperature on read, Threshold on read | 1 of 25 | 4 | none |
| RealMLP | RealMLP@2026-12-18 | 3 (2026-12-18) | model | GPU | 5 folds | Temperature on read, Threshold on read | 1 of 25 | 4 | none |
| LightGBM | LightGBM@2026-12-20 | 2 (2026-12-20) | model | CPU | 5 folds | Threshold on read | 1 of 25 | 3 | none |
| CatBoost | CatBoost@2026-12-18 | 3 (2026-12-18) | model | CPU | 5 folds | Threshold on read | 1 of 25 | 3 | none |
| TabM | TabM@2026-12-18 | 3 (2026-12-18) | model | GPU | 5 folds | Threshold on read | 1 of 25 | 3 | none |
| TabPack | TabPack@2026-12-18 | 3 (2026-12-18) | model | GPU | 5 folds | Threshold on read | 1 of 2 | 2 | none |
| EBM | EBM@2026-12-18 | 3 (2026-12-18) | model | CPU | 5 folds | Threshold on read | 1 of 25 | 3 | none |

A second row is the cheaper version of a line, shown next to it and outside the rating:
Causilo-1.5@2026-12-17 next to Causilo-1.5@2026-12-21b, KNN@2026-12-17 next to KNN@2026-12-23, LightPFN-2@2026-12-17 next to LightPFN-2@2026-12-23, Seldon-Mini@2026-12-17 next to Seldon-Mini@2026-12-23, Kumo-Tabular-Small@2026-12-18 next to Kumo-Tabular-Small@2026-12-23, Kumo-Tabular-Medium@2026-12-18 next to Kumo-Tabular-Medium@2026-12-23, Kumo-Tabular@2026-12-18 next to Kumo-Tabular@2026-12-23.

## Other entrants

Changes are what the entrant's entry states against its parent's. The scope is the dataset subsets the
replaced elements act on: an entrant has results of its own there, and its parent's on the others.

| Line | Entrant | Version | State | Parent | Scope | Changes | Picks | Note |
|---|---|---|---|---|---|---|---|---|
| Causilo-1.5 | Causilo-1.5@2026-12-17 | 1 (2026-12-17) | second row |  | every dataset |  |  |  |
| Kumo-Tabular | Kumo-Tabular@2026-12-18 | 2 (2026-12-18) | second row |  | every dataset |  |  |  |
| Kumo-Tabular-Medium | Kumo-Tabular-Medium@2026-12-18 | 2 (2026-12-18) | second row |  | every dataset |  |  |  |
| Kumo-Tabular-Small | Kumo-Tabular-Small@2026-12-18 | 2 (2026-12-18) | second row |  | every dataset |  |  |  |
| Seldon-Mini | Seldon-Mini@2026-12-17 | 1 (2026-12-17) | second row |  | every dataset |  |  |  |
| LightPFN-2 | LightPFN-2@2026-12-17 | 1 (2026-12-17) | second row |  | every dataset |  |  |  |
| KNN | KNN@2026-12-17 | 2 (2026-12-23) | second row |  | every dataset |  |  | Version 2 fits KNN again on all rows after a holdout. Its results of version 1 hold on every task that runs without one, so all but those with a decision threshold. |
| XGBoost | XGBoost@2026-12-21 | 3 (2026-12-18) | candidate | XGBoost@2026-12-18 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| LightGBM | LightGBM@2026-12-21 | 2 (2026-12-20) | candidate | LightGBM@2026-12-20 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| CatBoost | CatBoost@2026-12-21 | 3 (2026-12-18) | candidate | CatBoost@2026-12-18 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| EBM | EBM@2026-12-21 | 3 (2026-12-18) | candidate | EBM@2026-12-18 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| RandomForest | RandomForest@2026-12-21 | 3 (2026-12-18) | candidate | RandomForest@2026-12-18 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| ExtraTrees | ExtraTrees@2026-12-21 | 3 (2026-12-18) | candidate | ExtraTrees@2026-12-18 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| Linear | Linear@2026-12-21 | 3 (2026-12-18) | candidate | Linear@2026-12-18 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| RealMLP | RealMLP@2026-12-21 | 3 (2026-12-18) | candidate | RealMLP@2026-12-18 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| TabM | TabM@2026-12-21 | 3 (2026-12-18) | candidate | TabM@2026-12-18 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| TabPack | TabPack@2026-12-21 | 3 (2026-12-18) | candidate | TabPack@2026-12-18 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); on can-calibrate and can-threshold |  | A temperature and a decision threshold, fitted on the inner validation and kept where they help. |
| Causilo-1.5 | Causilo-1.5@2026-12-21 | 1 (2026-12-17) | candidate | Causilo-1.5@2026-12-17 | can-calibrate, can-threshold | calibration: Temperature(min_rows=500); decision: Threshold(min_rows=500, grid=99); validation: Holdout(fraction=0.2); on can-calibrate and can-threshold |  | A holdout of a fifth of the rows before the fit on all rows, for a temperature and a decision threshold. |
| TabPFN-3.5 | TabPFN-3.5@2026-12-23 | 1 (2026-12-17) | candidate | TabPFN-3.5@2026-12-17 | modality-text | features: with text TileText(cells=TileCells(llm='llama-3.1-8b'), n_components=30, window=(200, 800)); on modality-text | text: TILE, validation: none, threshold: on a holdout of a fifth of the rows, then a fit on all rows, temperature: none, ensemble: none, one config | TILE in place of TF-IDF as the text step, as Causilo-1.5@2026-12-21b. |
| TabPFN-3.5 | TabPFN-3.5@2026-12-21 | 1 (2026-12-17) | candidate | TabPFN-3.5@2026-12-17 | grouped-label-per-row | features: with group_key GroupKey(); on grouped-label-per-row |  | The group of each row as a column (the GroupKey step), which reaches tabpfn as `group_col`: a hash of the group's name, so it says which rows belong together and nothing a name says, and a group the fit did not see has a value the fit did not see. Certified with the step (ledger certify). |
| RealMLP | RealMLP@2026-12-21b | 4 (2026-12-21) | candidate | RealMLP@2026-12-18 | every dataset | version 4 in place of 3 |  | The default batch grows with the rows and the learning rate with it, and Adam runs fused on the GPU: twice as fast from 76,800 train rows, 3 to 4 times from 150,000. After the column caps the fallback steps fit one model on a holdout of a fifth of the rows instead of the bag. |
| TabM-A | TabM-A@2026-12-21b | 3 (2026-12-21) | candidate |  | every dataset |  |  | TabM split into stages with agent-written candidate modules per stage; the line that is tuned. A fit keeps at most 1,000 columns, runs the optimizers in fewer kernels, takes the out-of-fold prediction from the fit, and compiles the train loop from 5M training cells, 2 to 3 times faster there. Numerical preprocessing 6 keeps the columns with missing values. A prediction batch holds at most 262,144 cells, so a fit on 700 to 1,000 columns no longer fills the card. After a failure on memory or time the first fallback step fits one model on a holdout of a fifth of the rows instead of the bag. |

## Core roster

The entrants the core split counts are computed from, each at its default config on every split of a
dataset. A new model does not join it.

Causilo-1.5@2026-12-17, Kumo-Tabular@2026-12-18, Kumo-Tabular-Medium@2026-12-18, TabPFN-3.5@2026-12-17, Seldon@2026-12-17, LimiX-2-1016@2026-12-18, Causilo@2026-12-19, Kumo-Tabular-Small@2026-12-18, TabPFN-3.5-Fast@2026-12-17, Seldon-Mini@2026-12-17, LightPFN-2@2026-12-17, KNN@2026-12-17, XGBoost@2026-12-18, Linear@2026-12-18, RandomForest@2026-12-18, ExtraTrees@2026-12-18, RealMLP@2026-12-18, LightGBM@2026-12-20, CatBoost@2026-12-18, TabM@2026-12-18, TabPack@2026-12-18, EBM@2026-12-18.

## Runs

A run asks a question of its entrants. Its answer is what the maintainers read from its results and what
follows from it; a run without one is open.

| Run | Kind | Splits | Configs | Entrants | Results under | Question | Answer | Decisions |
|---|---|---|---|---|---|---|---|---|
| core-protocol-rc8 | datasets | full | 1 | the 22 of the core roster | the methods' own keys | How many outer splits does each of the 193 datasets of the release keep for core? | The core splits are 2,105 of the 3,473 outer splits, 3 to 60 per dataset, by the rule of the core splits (a floor of 3 splits, a price of 3e-4, whole repeats); arena/core_counts.json holds them. Its 22 methods are the core roster and the first entrant of each line. (2026-12-20, maintainers) | 2026-12-20 core-roster, choose |
| tuning-20-configs | study | core | 20 | XGBoost@2026-12-18, LightGBM@2026-12-20, CatBoost@2026-12-18, RandomForest@2026-12-18, ExtraTrees@2026-12-18, Linear@2026-12-18, TabM-A@2026-12-21b | the methods' own keys | What do 20 configs add over the default config of the tree models, the linear model and TabM-A, and where does TabM-A stand next to TabM? | open |  |
| realmlp-tuning | model | core | 20 | RealMLP@2026-12-21b | realmlp-tuning | Does the faster fit of RealMLP keep the errors of its default config, and what do 20 configs add to it? | open |  |
| calibration-validated | study | core | 1 | XGBoost@2026-12-21, LightGBM@2026-12-21, CatBoost@2026-12-21, EBM@2026-12-21, RandomForest@2026-12-21, ExtraTrees@2026-12-21, Linear@2026-12-21, RealMLP@2026-12-21, TabM@2026-12-21, TabPack@2026-12-21 | calibration-validated | Do a temperature and a decision threshold, fitted on the inner validation, lower the test error of the methods that validate? | A temperature for RandomForest, ExtraTrees, Linear and RealMLP; none for XGBoost, LightGBM, CatBoost, EBM, TabM and TabPack, which change by less than 0.15%. A decision threshold for every model. Both are applied when results are read (the post-hoc decision of 2026-12-21), so these entrants stay candidates. (2026-12-21, maintainers) | 2026-12-21 post-hoc |
| calibration-foundation | model | core | 1 | Causilo-1.5@2026-12-21 | calibration-foundation | Does a foundation model gain from a temperature and a decision threshold when it holds out a fifth of its rows to fit them? | No temperature for a foundation model. The threshold helps where a metric takes labels, so a model without validation holds out a fifth of its rows on the tasks where a threshold can change the error (decision_validation in the config), and the run decision-holdout fits them so. (2026-12-21, maintainers) |  |
| text-tile | study | core | 1 | Causilo-1.5@2026-12-21b, KNN@2026-12-23, LightPFN-2@2026-12-23, Seldon-Mini@2026-12-23, Kumo-Tabular-Small@2026-12-23, Kumo-Tabular-Medium@2026-12-23, Kumo-Tabular@2026-12-23, TabPFN-3.5@2026-12-23 | text-tile | Does TILE, the embedding of each text cell by a truncated language model that reads its row, lower the test error against TF-IDF as the text step? | TILE for Causilo-1.5, Kumo-Tabular, Kumo-Tabular-Medium, Kumo-Tabular-Small, Seldon-Mini, LightPFN-2 and KNN, with TF-IDF as the second row of each. TF-IDF for TabPFN-3.5, whose Elo does not rise. The models outside the run keep TF-IDF until the refresh. (2026-12-23, maintainers) | 2026-12-23 choose; 2026-12-23 second-row; 2026-12-23 choose; 2026-12-23 second-row |
| decision-holdout | study | core, on can-threshold | 1 | Causilo-1.5@2026-12-17, Kumo-Tabular@2026-12-18, Kumo-Tabular-Medium@2026-12-18, TabPFN-3.5@2026-12-17, Seldon@2026-12-17, LimiX-2-1016@2026-12-18, Causilo@2026-12-19, Kumo-Tabular-Small@2026-12-18, TabPFN-3.5-Fast@2026-12-17, Seldon-Mini@2026-12-17, LightPFN-2@2026-12-17, KNN@2026-12-17 | the methods' own keys | What do the models without validation predict on the tasks where a decision threshold can change the error, when they hold out a fifth of their rows for it and then fit again on all rows? | The holdout gives every model without validation a threshold that lowers its test error, so it stays the default (decision_validation in the config): on the threshold scope such a model holds out a fifth of its rows, fits again on all rows, and the threshold is fitted on the held-out predictions when the results are read. Its results on the scope replace those of the full run. Open: whether inner cross-validation in place of the holdout fits a better threshold, at about k times the fit cost. (2026-12-22, maintainers) |  |
| group-key | model | core | 1 | TabPFN-3.5@2026-12-21 | group-key | Does the group of each row, handed to TabPFN-3.5 as a column, lower its test error on the grouped tasks whose rows have labels of their own? | No clear gain: the line of TabPFN-3.5 stays as it is and the entrant stays a candidate, to revisit if other methods or entrants read group keys to a clearly different effect. On these splits no test row's group is in train, so the key is one the fit did not see at predict time. (2026-12-21, maintainers) |  |

## Subsets in use

The dataset subsets an entrant differs from its parent on, or a run is on (`dataset_subsets.py`).

| Subset | Datasets |
|---|---|
| grouped-label-per-row | the release declares a label per row |
| modality-text | a text column |
| can-calibrate | classification tasks whose metric reads probabilities as values, not their order alone |
| can-threshold | binary tasks whose metric takes labels; fewer than metric-decision, whose other metrics pick the cut-off themselves or have several classes |

## Open questions

What the protocol leaves open, and what takes it up again.

| Question | State | What holds now | Taken up again by | Run |
|---|---|---|---|---|
| Which of the models outside the run text-tile gain from TILE in place of TF-IDF on the text datasets? | parked | TF-IDF for the 14 models that have not run with TILE (R-UPDATE-6). | The next refresh: a new dataset release, or a maintainer's call. |  |
| What do 20 configs add over the default config, and does one model lead because it was tuned? | next | Every model is on the leaderboard with its default config; a tuned model runs 20 configs. |  |  |
| Would more than 20 configs change the order of the models? | parked | A tuned model runs 20 configs. | The result of twenty-configs, if the gain has not levelled off by then. |  |
| Do inner folds in place of the holdout fit a better threshold for the models without validation? | parked | They hold out a fifth of their rows on such a task and then fit again on all rows. | Ten datasets on which a threshold can change the error. |  |
| Should the inner folds of temporal tasks leave the gap the test window has? | parked | A validation block sits next to its fit rows in time, as in BeyondArena. | A sign that a chosen config or a stopping point is worse on the tasks with a gap. |  |
| Should the rows of a class with fewer than two rows be fitted on instead of left out? | parked | They are in no fit and no validation. No split of the release drops a row. | The first split that drops a row (`rows_dropped` of its record). |  |

## Decisions

| Day | Decision | Entrants | Evidence | Run | By |
|---|---|---|---|---|---|
| 2026-12-20 | core-roster, choose | the 22 of the core roster | The core splits are 2,105 of the 3,473 outer splits, 3 to 60 per dataset, by the rule of the core splits (a floor of 3 splits, a price of 3e-4, whole repeats); arena/core_counts.json holds them. Its 22 methods are the core roster and the first entrant of each line. The 22 methods complete on all 3,473 splits of the 193 datasets with no imputed cell. | core-protocol-rc8 | maintainers |
| 2026-12-21 | post-hoc calibration = Temperature | RandomForest@2026-12-18, ExtraTrees@2026-12-18, Linear@2026-12-18, RealMLP@2026-12-18 | A temperature for RandomForest, ExtraTrees, Linear and RealMLP; none for XGBoost, LightGBM, CatBoost, EBM, TabM and TabPack, which change by less than 0.15%. A decision threshold for every model. Both are applied when results are read (the post-hoc decision of 2026-12-21), so these entrants stay candidates. Each stored fit scored with and without the elements on all 432 splits. Mean change of the test error with the temperature: ExtraTrees -1.63%, Linear -1.62%, RandomForest -1.52%, RealMLP -0.88%, CatBoost and TabM -0.13%, EBM -0.08%, LightGBM -0.01%, TabPack +0.03%, XGBoost +0.04%. The threshold changes the error on the one core dataset whose binary metric takes labels (normalized_early_detection_utility), by -24% to -38% for every model. Elo against the parents, all intervals overlapping: Linear +8.4, RandomForest +7.3, ExtraTrees +6.8, TabPack +4.0, EBM +3.1, CatBoost +2.5, TabM +1.4, LightGBM +0.9, XGBoost 0. | calibration-validated | maintainers |
| 2026-12-23 | choose | Causilo-1.5@2026-12-21b | The pilot of TILE, on the 22 text datasets (140 core splits): Elo 1453 against 1371 with TF-IDF there and 1298 against 1293 on all data. The error falls by 9.4% on average (95% interval 2.8% to 16.9%), on 13 of the 22 datasets, at about four times the cost per split. The memory test of its language model flags no dataset (10 clear, 12 with cells too short for a verdict). | text-tile | maintainers |
| 2026-12-23 | second-row | Causilo-1.5@2026-12-17 | TF-IDF is the cheaper version of the line: about a quarter of the cost per split on the text datasets. | text-tile | maintainers |
| 2026-12-23 | choose | KNN@2026-12-23, LightPFN-2@2026-12-23, Seldon-Mini@2026-12-23, Kumo-Tabular-Small@2026-12-23, Kumo-Tabular-Medium@2026-12-23, Kumo-Tabular@2026-12-23 | TILE for Causilo-1.5, Kumo-Tabular, Kumo-Tabular-Medium, Kumo-Tabular-Small, Seldon-Mini, LightPFN-2 and KNN, with TF-IDF as the second row of each. TF-IDF for TabPFN-3.5, whose Elo does not rise. The models outside the run keep TF-IDF until the refresh. All 140 core splits of the 22 text datasets for each of the 8 models, no imputed cell, each model swapped in alone. Mean change of the test error with its 95% interval, and the change of the Elo on the text datasets and on all data: Causilo-1.5 -9.4% (-16.7 to -2.8), +73, +5; Kumo-Tabular -8.7% (-15.3 to -2.8), +97, +8; Kumo-Tabular-Medium -9.3% (-15.8 to -3.2), +133, +12; Kumo-Tabular-Small -8.3% (-14.2 to -2.8), +125, +12; Seldon-Mini -9.1% (-15.3 to -3.4), +129, +13; LightPFN-2 -7.7% (-14.3 to -1.9), +136, +14; KNN -12.9% (-22.7 to -3.1), +376, +32; TabPFN-3.5 -7.1% (-14.3 to -0.7), -12, -1. Almost all of the gain is on six datasets, picked out after the results were read: huntprohibited_1m, phreshphish_phishing_pages, emscad, wine_world_cost, kickstarter and mercari_price_suggestion. TILE adds about 2.20 USD per text split, almost all for the embeddings. | text-tile | maintainers |
| 2026-12-23 | second-row | KNN@2026-12-17, LightPFN-2@2026-12-17, Seldon-Mini@2026-12-17, Kumo-Tabular-Small@2026-12-18, Kumo-Tabular-Medium@2026-12-18, Kumo-Tabular@2026-12-18 | TF-IDF is the cheaper version of each line: 0.05 to 0.19 USD per split on the text datasets, against 2.21 to 2.38 USD with TILE. | text-tile | maintainers |

## Versions

Every version of a method of the ledger, with the entrant that runs it.

| Method | Version | Frozen on | Entrant | What changed |
|---|---|---|---|---|
| Causilo-1.5 | 1 | 2026-12-17 | Causilo-1.5@2026-12-21b | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times Column cap: AutoGluon's ag.keep_top_features, same columns. |
| Kumo-Tabular | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| Kumo-Tabular | 2 | 2026-12-18 | Kumo-Tabular@2026-12-23 | The fallback steps first halve the members (8 for the large model, 4 for the medium and small ones after their fit without the KV cache), then keep 1,000 columns, then give each member a context of 100,000 training rows, then 50,000 rows and 500 columns, in place of caps computed from the cells of the contexts and the bytes of the KV cache. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| Kumo-Tabular-Medium | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| Kumo-Tabular-Medium | 2 | 2026-12-18 | Kumo-Tabular-Medium@2026-12-23 | The fallback steps first halve the members (8 for the large model, 4 for the medium and small ones after their fit without the KV cache), then keep 1,000 columns, then give each member a context of 100,000 training rows, then 50,000 rows and 500 columns, in place of caps computed from the cells of the contexts and the bytes of the KV cache. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| TabPFN-3.5 | 1 | 2026-12-17 | TabPFN-3.5@2026-12-21 | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| Seldon | 1 | 2026-12-17 | Seldon@2026-12-17 | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| LimiX-2-1016 | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| LimiX-2-1016 | 2 | 2026-12-18 | LimiX-2-1016@2026-12-18 | The fallback steps draw the training rows with the pipeline's sampler, which keeps whole groups and the newest rows (at most 20,000 rows and 2M cells, at least 5,000 rows; then 10,000 rows and 1M cells, at least 2,500), keep 200 then 100 columns and 16 then 8 members, and score the query rows in parts of 100,000 rows. Fits are no longer sized from a model of the predict time. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| Causilo | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| Causilo | 2 | 2026-12-19 | Causilo@2026-12-19 | Fallback steps: AutoGluon's ag.keep_top_features and ag.subsample_cells, sampled per fit by AutoGluon (whole groups, each class's share). |
| Kumo-Tabular-Small | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| Kumo-Tabular-Small | 2 | 2026-12-18 | Kumo-Tabular-Small@2026-12-23 | The fallback steps first halve the members (8 for the large model, 4 for the medium and small ones after their fit without the KV cache), then keep 1,000 columns, then give each member a context of 100,000 training rows, then 50,000 rows and 500 columns, in place of caps computed from the cells of the contexts and the bytes of the KV cache. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| TabPFN-3.5-Fast | 1 | 2026-12-17 | TabPFN-3.5-Fast@2026-12-17 | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| Seldon-Mini | 1 | 2026-12-17 | Seldon-Mini@2026-12-23 | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| LightPFN-2 | 1 | 2026-12-17 | LightPFN-2@2026-12-23 | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| KNN | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| KNN | 2 | 2026-12-23 | KNN@2026-12-23 | After a holdout, KNN is fitted again on all rows, so the model that predicts test holds the rows of both sides. A run without validation is the same as before. |
| XGBoost | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| XGBoost | 2 | 2026-12-17 |  | Fallback steps after a failure on memory or time: folds one after the other, max_depth capped at 7, at most 50,000 then 25,000 columns, then a row sample. |
| XGBoost | 3 | 2026-12-18 | XGBoost@2026-12-21 | The row-capped fallback steps draw within Data Foundry's rows for the row budget, with whole groups and the newest rows of a temporal task (stratified_subsample v2); the feature steps fit on Data Foundry's rows. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| Linear | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| Linear | 2 | 2026-12-17 |  | Fallback steps after a failure on memory or time: folds one after the other, then a row sample. |
| Linear | 3 | 2026-12-18 | Linear@2026-12-21 | The row-capped fallback steps draw within Data Foundry's rows for the row budget, with whole groups and the newest rows of a temporal task (stratified_subsample v2); the feature steps fit on Data Foundry's rows. |
| RandomForest | 1 | 2026-12-17 |  | classification_criterion: entropy by default on classification, gini and entropy in the search space (issue #203) |
| RandomForest | 2 | 2026-12-17 |  | Fallback steps after a failure on memory or time: folds one after the other, max_features capped at 0.5, then a row sample. |
| RandomForest | 3 | 2026-12-18 | RandomForest@2026-12-21 | The row-capped fallback steps draw within Data Foundry's rows for the row budget, with whole groups and the newest rows of a temporal task (stratified_subsample v2); the feature steps fit on Data Foundry's rows. |
| ExtraTrees | 1 | 2026-12-17 |  | classification_criterion: entropy by default on classification, gini and entropy in the search space (issue #203) |
| ExtraTrees | 2 | 2026-12-17 |  | Fallback steps after a failure on memory or time: folds one after the other, max_features capped at 0.25, then a row sample. |
| ExtraTrees | 3 | 2026-12-18 | ExtraTrees@2026-12-21 | The row-capped fallback steps draw within Data Foundry's rows for the row budget, with whole groups and the newest rows of a temporal task (stratified_subsample v2); the feature steps fit on Data Foundry's rows. |
| RealMLP | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| RealMLP | 2 | 2026-12-17 |  | Fallback steps after a failure on memory or time: folds one after the other, at most 50,000 then 25,000 columns, then a row sample. |
| RealMLP | 3 | 2026-12-18 | RealMLP@2026-12-21 | The row-capped fallback steps draw within Data Foundry's rows for the row budget, with whole groups and the newest rows of a temporal task (stratified_subsample v2); the feature steps fit on Data Foundry's rows. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| RealMLP | 4 | 2026-12-21 | RealMLP@2026-12-21b | Wrapper: the default batch grows with the rows (256 below 76,800 train rows, doubled while an epoch keeps 150 steps, at most 4,096) and the learning rate with the batch; pytabkit's Adam runs fused on the GPU. Fallback steps: after the column caps one model on a holdout of a fifth of the rows instead of the bag, then the row samples. |
| LightGBM | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| LightGBM | 2 | 2026-12-20 | LightGBM@2026-12-21 | fallback steps: column cap 50,000, then 25,000 columns and a row cap (as CatBoost) |
| CatBoost | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| CatBoost | 2 | 2026-12-17 |  | Fallback steps after a failure on memory or time: folds one after the other, at most 50,000 then 25,000 columns, then a row sample. |
| CatBoost | 3 | 2026-12-18 | CatBoost@2026-12-21 | The row-capped fallback steps draw within Data Foundry's rows for the row budget, with whole groups and the newest rows of a temporal task (stratified_subsample v2); the feature steps fit on Data Foundry's rows. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| TabM | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| TabM | 2 | 2026-12-17 |  | Fallback steps after a failure on memory or time: folds one after the other, then at most 20,000 then 5,000 columns with a row sample. |
| TabM | 3 | 2026-12-18 | TabM@2026-12-21 | The row-capped fallback steps draw within Data Foundry's rows for the row budget, with whole groups and the newest rows of a temporal task (stratified_subsample v2); the feature steps fit on Data Foundry's rows. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| TabPack | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| TabPack | 2 | 2026-12-17 |  | Fallback steps after a failure on memory or time: at most 5,000 then 2,000 columns with a row sample. |
| TabPack | 3 | 2026-12-18 | TabPack@2026-12-21 | The row-capped fallback steps draw within Data Foundry's rows for the row budget, with whole groups and the newest rows of a temporal task (stratified_subsample v2); the feature steps fit on Data Foundry's rows. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| EBM | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| EBM | 2 | 2026-12-17 |  | Fallback steps after a failure on memory or time: folds one after the other, interactions capped at 500 pairs, at most 5,000 then 1,000 columns, then a row sample. |
| EBM | 3 | 2026-12-18 | EBM@2026-12-21 | The row-capped fallback steps draw within Data Foundry's rows for the row budget, with whole groups and the newest rows of a temporal task (stratified_subsample v2); the feature steps fit on Data Foundry's rows. Column cap: AutoGluon's ag.keep_top_features, same columns. |
| TabM-A | 1 | 2026-12-17 |  | DefaultValidation v2: entities kept apart in grouped and IID folds; GroupContext v3: last value independent of row order at tied times |
| TabM-A | 2 | 2026-12-21 |  | Fallback steps after a failure on memory or time: TabM's column and row caps (at most 20,000 then 5,000 columns with a row sample). Inductive inference: regression inference 6 scales the head variance by its median over training rows, and the test-time noise (regression inference 4, classification inference 2) uses the same noise vectors for every row, so no prediction reads the rows predicted with it. |
| TabM-A | 3 | 2026-12-21 | TabM-A@2026-12-21b | A fit keeps the 1,000 columns of the highest F-score (the fallback steps take no column cap of TabM's). Wrapper: fused AdamW and foreach Lion, the out-of-fold prediction from the fit, the train loop compiled on the GPU from 5M training cells; shared training batches as a hyperparameter, off by default. Numerical preprocessing 6 takes its clipping bounds over the values a column has, so a column with a missing value is kept (the package emptied it); a config whose numerical preprocessing leaves no input feature fits with the reference preprocessing, index 0, and records it. After a failure on memory or time an attempt fits one model on a holdout of a fifth of the rows instead of the bag, then also on TabM's row caps. |
