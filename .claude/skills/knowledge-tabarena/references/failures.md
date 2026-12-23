# Failures and fallback steps

What happens when an item does not finish. Attempts, kill margins and memory guards are the defaults of `RunConfig.failures`
(`run_config.py::FailurePolicy`), which no config changes.

| Id | Rule | Held by |
|---|---|---|
| R-FAIL-1 | The benchmark never substitutes a subsample, a cheaper config or another prediction on its own. The only reductions are the fallback steps a model declares (R-FAIL-13). | `tabarena/run/item.py::run_item` |
| R-FAIL-2 | Every failed item has a failure record with an exit cause, written by the item for an exception and by the launcher for an item it killed. | `tabarena/run/item.py::record_failure` |
| R-FAIL-3 | A method is complete when every failure is fixed and rerun, or signed off as unfixable by a maintainer with a class and a reason. Fixing comes first, and only infrastructure failures and preemptions are rerun automatically. | `tabflow/triage.py::triage` |
| R-FAIL-4 | A method is complete, complete with exclusions, or incomplete, and an incomplete one enters no leaderboard. A method that ran on a release without some dataset is partial: nothing is imputed there, and its row is marked. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::method_state` |
| R-FAIL-5 | Imputation happens only in evaluation and only on the failed splits. The first entry of `config.rating.reference` stands in, and `max_imputed_share` and `max_failed_share_of_dataset` of `config.rating` can bound it. | `tabarena/contexts/tabarena_v0pt2/evaluation.py::EvaluationSettings` |
| R-FAIL-6 | A size limit is data on the method's class, depends only on size and is known before the run. A task beyond it is unsupported input. | `tabarena/method/settings.py::largest_fit_rows` |
| R-FAIL-7 | No threshold is placed around failing datasets, and no item gets extra time or other hardware. The budget and the machine tier follow from the train cells of the task alone (`large_above_cells`), are set before the run, and hold for every method. | `tabarena/run/budget.py::BudgetPolicy` |
| R-FAIL-8 | A worker told to end while its host is nearly out of memory records its item as out of memory, and the item does not run again as a preemption. | `tabflow/launcher.py::MemoryWatch` |
| R-FAIL-9 | A crash from outside the method is asked for again with `tabflow rerun`. After a fix in the code, `tabflow triage --rerun-store` plans the items as the next attempts, with the budget and study they had, and the last attempt governs. | `tabflow/worker.py::runs_again` |
| R-FAIL-10 | A test or smoke run ends with no failed item and no imputed cell. The `smoke` study is sized so that no registry method misses its limits, so a failed item there is a defect to fix. | `tabarena/contexts/tabarena_v0pt2/studies.py::SMOKE_ROWS` |
| R-FAIL-11 | A failure of the environment fails the job and no item: a worker computes on every card before it takes an item, and a launch refuses a build of torch that cannot use the card. | `tabflow/worker.py::check_gpus` |
| R-FAIL-12 | A method is told a share of the item's memory (`FitContext.memory_gb`) that stays below the memory guards. On a whole machine a model fitted through AutoGluon reads the free memory of the host itself. | `tabarena/run/machine.py::METHOD_MEMORY` |
| R-FAIL-13 | A model declares its fallback steps, least reduction first, the same for every dataset. An item runs without one first, moves to the next step after it ran out of memory or time, and its record names the step; a new step is a new version of the method. | `tabarena/method/settings.py::RESOURCE_CAUSES` |

## The fallback ladder

```mermaid
flowchart TD
    A[Item runs the model as it is] --> B{Finished?}
    B -- yes --> R[Record]
    B -- "memory or time" --> C{Another declared step?}
    C -- yes --> D[Run at the next step, named in the record] --> B
    C -- no --> F[Failure record]
    B -- "any other cause" --> F
    F --> G{Outside the method?}
    G -- yes --> H[tabflow rerun]
    G -- no --> I[Fix the model or add a step, freeze a version, triage]
```

A rerun, a study or a new version starts each dataset at the step its earlier run needed there (R-ARENA-23). Starting
lower is a person's call that the agent asks for. How to choose and order steps is in the benchmark-model skill,
section "Fallback steps".
