# Scoring, post-processing and tuning

The elements are in `config.post_hoc`, their limits in `config.post_hoc_rules`, and the tuning values in
`config.tuning`.

## Scoring and post-processing

| Id | Rule | Held by |
|---|---|---|
| R-SCORE-1 | The validation error is computed by TabArena on the validated rows with the task scorer. It is not read from AutoGluon. | `tabarena/pipeline/post.py::validation_error` |
| R-SCORE-2 | The raw and the final test error are both stored. | `tabarena/run/record.py::RunRecord` |
| R-SCORE-3 | A method states the metric its fit uses as `fit_metric`: the task scorer, a metric name of its library, or none. The record stores what the fit used. | `tabarena/certify/checks.py::metric_in_fit` |
| R-SCORE-4 | Calibration is tried when the metric reads probabilities as values (the subset `can-calibrate`), and the decision rule when it takes labels. Each is fitted on validated rows and kept only when it lowers the task error on validated rows it was not fitted on. | `tabarena/pipeline/elements/calibration.py::reads_order_only` |
| R-SCORE-5 | A method without validation gets no calibration, no decision rule, and no tuned or ensembled entry. | `tabarena/pipeline/post.py::fit_post` |
| R-SCORE-6 | Nothing is scored through AutoGluon. `Split.score` scores the test rows. | `tabarena/run/item.py::run_item` |
| R-SCORE-7 | Probabilities are handed over, stored and scored as an array with one column per class in the order of `TaskInfo.classes`. `Predictions` refuses a DataFrame of probabilities. | `tabarena/systems/_method.py::_in_class_order` |
| R-SCORE-8 | Where a regression target ships transformed, predictions are held to the range of the train targets, widened by one span on each side, alike for every method. A prediction that is NaN or infinite makes the record invalid on every task. | `tabarena/pipeline/post.py::ValueBounds` |
| R-SCORE-9 | TabArena's fast kernels compute the task metric inside fits and simulations where they give the task scorer's error to rounding; the task scorer computes the rest. The test error of a record is always `Split.score`. | `tabarena/metrics/task_scorer.py::fast_scorer` |
| R-SCORE-10 | On the leaderboard, calibration and the decision rule are fitted when results are read and not in the run: `config.post_hoc` for every model, with the elements a `post-hoc` decision gave its line. A record whose run fitted an element keeps its own, and a system gets none. | `tabarena/store/rescore.py::with_post` |

## Tuning

| Id | Rule | Held by |
|---|---|---|
| R-TUNE-1 | Every split of every task runs the same prefix of configs. A tuned model runs the count in `config.tuning`, and the leaderboard shows the count a decision gave the entrant, one until then; a model without a search space runs config 0. | `tabarena/contexts/tabarena_v0pt2/arena/config.py::TabArenaV0pt2Alpha` |
| R-TUNE-2 | Two tuned views come from the same records: a fixed number of configs, and a fixed time per dataset that uses the configs of the prefix in order. | `tabarena/contexts/tabarena_v0pt2/tuning.py::tune` |
| R-TUNE-3 | The time view charges every second on the method's clock, and a config that hit a deadline is charged the full deadline. | `tabarena/store/source.py::charged_seconds` |
| R-TUNE-4 | A custom tuning algorithm is a system. | `tabarena/method/system.py::SystemMethod` |
| R-TUNE-5 | A config-system is a portfolio of configs that stands for the search of a model. Its one entry is the ensemble over them, with the kind of a system. | `tabarena/method/registry.py::MethodEntry` |
