# Updating the leaderboard with a better step

For every change that is not tied to one model: a text encoder, a feature step, a calibration, a validation. The
values are the defaults of `RunConfig.updates` (`run_config.py::UpdatePolicy`).

| Id | Rule | Held by |
|---|---|---|
| R-UPDATE-1 | A new step names the subset it acts on and runs first as a pilot: one strong model on the splits of that subset. A pilot without a higher Elo there ends with a written answer. | `tabarena/contexts/tabarena_v0pt2/run_config.py::UpdatePolicy` |
| R-UPDATE-2 | Before other models run with a step, it is priced (R-TIME-14), it states what it was trained on (R-ARENA-26), and a pretrained part has passed its leak check (R-ACCESS-8, R-ACCESS-9). | `tabarena/contexts/tabarena_v0pt2/run_config.py::UpdatePolicy` |
| R-UPDATE-3 | Round one reruns the union of the Pareto front and the top models, taken on the affected subset and on all data. Each runs on the affected subset only. | `tabarena/contexts/tabarena_v0pt2/run_config.py::UpdatePolicy` |
| R-UPDATE-4 | A model takes the step when it has the higher Elo on the affected subset and a maintainer judges that this is not noise. The agent shows the paired gain with its interval, the overall Elo and the cost. | `tabarena/contexts/tabarena_v0pt2/ledger/read.py::Comparison` |
| R-UPDATE-5 | When neither version beats the other on both error and cost, the cheaper one stays as a marked second row (decision `second-row`). It is outside the rating, its Elo comes from swapping it in, and a line has at most two rows. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Decision` |
| R-UPDATE-6 | All other models wait for the refresh, a new dataset release or a maintainer's call. They then get every step accepted since the last one in a single run. | `tabarena/contexts/tabarena_v0pt2/run_config.py::UpdatePolicy` |
| R-UPDATE-7 | The cost of a round is a maintainer's call every time. `RunConfig.updates` holds recommendations per model and per round, no caps, and the agent states the estimate next to them before it launches. | `tabarena/contexts/tabarena_v0pt2/run_config.py::UpdatePolicy` |
| R-UPDATE-8 | A decided choice stands until its question's `reopen` trigger is met, someone shows evidence that can be repeated on our splits, or a refresh is due. | `tabarena/contexts/tabarena_v0pt2/ledger/model.py::Question` |

## The path

The picture of the seven steps is in the [README](../README.md#a-better-step-from-idea-to-leaderboard).

A maintainer signs steps 4 (the cost), 5, 6 and 7. The agent prepares the numbers for each.
