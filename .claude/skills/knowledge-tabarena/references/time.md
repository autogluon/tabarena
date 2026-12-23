# Clocks, budgets and cost

What counts as a method's time and what an entry costs. The limits, machines and prices themselves are fields of the
config (`arena/config.py`).

| Id | Rule | Held by |
|---|---|---|
| R-TIME-1 | The fit clock covers a sampler the method named, every feature step (computed, or the stored seconds of a cache hit), the inner splits, every fit and validation prediction, the refit, and calibration and the decision rule fitted in the run. | `tabarena/run/item.py::run_item` |
| R-TIME-2 | The predict clock covers the feature steps on the test rows, the predict call, and applying calibration and the decision rule. | `tabarena/run/recorder.py::CLOCKS` |
| R-TIME-3 | Loading, staging, warm-up, the default sampler and loading for inference are timed as infrastructure and charged to no method. | `tabarena/run/recorder.py::Recorder` |
| R-TIME-4 | A work item has one `Budget` with a fit limit, a predict limit and a set-up limit. It follows from the task and is the same for every method. | `tabarena/run/budget.py::Budget` |
| R-TIME-5 | The limits are fields of the config: `fit_limit`, `predict_limit`, `setup_limit`, and `system_fit_limit` as a multiple for a system. A run under other limits is a study. | `tabarena/contexts/tabarena_v0pt2/arena/config.py::TabArenaV0pt2Alpha` |
| R-TIME-6 | The launcher enforces every deadline from outside the item's process, at the limit times the factor plus the grace of `config.failures`. A method's own handling of its time limit only decides whether it stops in time. | `tabflow/launcher.py::watch` |
| R-TIME-7 | `warmup` sees no data and `prepare_predict` sees no test rows; both are untimed under the set-up limit. A timed fit of a model imports nothing the warm-up missed, and a system without a warm-up imports inside its own budget. | `tabarena/certify/checks.py::warmup` |
| R-TIME-8 | A bag that finishes its first repeat in time counts with the repeats it finished, and the record says how many. | `tabarena/method/report.py::FitReport` |
| R-TIME-9 | Time per 1,000 rows is computed in evaluation from stored seconds and row counts, never while a run is timed. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::PER_1K` |
| R-TIME-10 | A feature step read from the cache counts on every clock, limit and cap with the seconds its entry stored. The seconds of the read itself are on no clock. | `tabarena/run/recorder.py::Recorder` |
| R-TIME-11 | The warm-up of an item knows the problem type of its task, and an AutoGluon model is then fitted once on made-up rows of that kind. The random state is the same after it. | `tabarena/method/autogluon.py::AutoGluonMethod` |
| R-TIME-12 | A finished record whose fit or predict clock is past the arena's deadline ran under another budget and is no record of its planned item. A study is not held against the arena's budgets. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::method_state` |
| R-TIME-13 | The train time of an entry is the time to deploy: the feature steps once, and the fit clock of every trained config. The time to infer is the feature steps on the test rows once, and the model predict of every predicting config. | `tabarena/contexts/tabarena_v0pt2/tuning.py::Tuner` |
| R-TIME-14 | The cost of an entry is its seconds times the spot price (`config.prices`) of the machine that computed them; a cached feature step is priced at the machine that built its entry. Seconds without a known machine leave the entry without a cost. | `tabarena/contexts/tabarena_v0pt2/arena/prices.py::usd_per_hour` |
| R-TIME-15 | The reported time includes choosing the ensemble and fitting the threshold and the temperature, measured once when results are packed. Failed attempts before a fallback step are not in it. A submitter may switch these steps off to be faster. | `tabarena/contexts/tabarena_v0pt2/tuning.py::Tuner` |
