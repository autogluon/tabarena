# Seeds and inner validation

## Seeds

| Id | Rule | Held by |
|---|---|---|
| R-SEED-1 | Every seed is derived from the root seed of the dataset in its task spec, with the repeat, the fold, the config and the replicate. | `tabarena/run/seeds.py::Seeds` |
| R-SEED-2 | The data seed does not depend on the config, so every config of a method has the same inner folds on a split. | `tabarena/run/seeds.py::Seeds` |
| R-SEED-3 | Bag child k gets the model seed plus k when the method varies its seed per child, and the model seed otherwise. | `tabarena/run/seeds.py::Seeds` |
| R-SEED-4 | The one fit on all sampled rows (the refit, or a fit without validation) has a seed of its own. | `tabarena/run/seeds.py::REFIT_KEY` |
| R-SEED-5 | The adapter hands AutoGluon the model seed, never as a hyperparameter of the config. | `tabarena/method/autogluon.py::AutoGluonMethod` |
| R-SEED-6 | Replicate 0 is the leaderboard. Any other replicate is a study under its own name. | `tabarena/contexts/tabarena_v0pt2/context.py::TabArenaV0pt2Context` |

## Inner validation

| Id | Rule | Held by |
|---|---|---|
| R-VAL-1 | TabArena builds every inner split and hands AutoGluon explicit row positions. | `tabarena/pipeline/elements/validation.py::DefaultValidation` |
| R-VAL-2 | The inner validation of the leaderboard is `config.validation`: stratified folds, repeated on tiny tasks. Grouped tasks keep a group on one side, and temporal tasks get blocked folds without the outer gap. | `tabarena/contexts/tabarena_v0pt2/arena/config.py::TabArenaV0pt2Alpha` |
| R-VAL-3 | The rows of a class with fewer than two rows, or fewer than two groups, are dropped from every fit. | `tabarena/pipeline/elements/validation.py::rare_class_rows` |
| R-VAL-4 | No method is handed folds. A model's adapter builds them from the splitter in its settings, and a system validates on its own. | `tabarena/method/system.py::SystemMethod` |
| R-VAL-5 | A method reports its validation as a typed object or reports none. The run checks that every validated row has one prediction per repeat and that no model validated rows of a group or unit it also fitted. | `tabarena/pipeline/post.py::check_validation` |
| R-VAL-6 | A method names no validation only when its fit stops on no validation rows or its config fixes the rounds or epochs. | `tabarena/certify/checks.py::fit_without_validation` |
| R-VAL-7 | The sampler, the inner splits and the final model are fixed per method version. A config may set feature steps, calibration and the decision rule through `pipe.` keys, and nothing else. | `tabarena/method/settings.py::CONFIG_ELEMENTS` |
| R-VAL-8 | Tuning and ensembling simulations combine only configs that validated the same rows. | `tabarena/contexts/tabarena_v0pt2/tuning.py::Tuner` |
| R-VAL-9 | A bag child stops training on its validation fold. A third row set for early stopping is an ablation. | `tabarena/method/autogluon.py::takes_stop_rows` |
| R-VAL-10 | The built-in splitters keep no gap between temporal folds. The ablation that keeps it (`DefaultValidation(gap=True)`) drops it where it costs a fold or most of its rows, and tags the entry. | `tabarena/pipeline/elements/validation.py::GAP_DROPPED` |
| R-VAL-11 | A model that runs without validation gets `config.decision_validation`, a holdout, on the tasks where a threshold can change the error (the subset `can-threshold`), and is then fitted again on all rows. Everywhere else it runs without validation. | `tabarena/run/plan.py::plan` |
