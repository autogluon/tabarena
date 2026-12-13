# bencheval

Benchmark evaluation for tabular machine learning. bencheval turns a table of per-task results into a
leaderboard with Elo, mean ranks, win rates and improvability, each with a bootstrap confidence interval
where one applies. It is the leaderboard engine behind [TabArena](https://tabarena.ai/) and is developed
in the [TabArena repository](https://github.com/autogluon/tabarena). It does not depend on the `tabarena`
package, so any benchmark that produces `(method, task, metric_error)` rows can use it.

> **Experimental.** The API is still moving. Pin the version you evaluate with; every `tabarena`
> release pins the matching `bencheval` release.

## Install

```bash
pip install --pre bencheval                             # scores and leaderboards
pip install --pre "bencheval[plot]"                     # and matplotlib and plotly for the plots
pip install --pre "bencheval[plot,critical-diagrams]"   # and autorank for critical-difference diagrams
```

Releases on PyPI are pre-releases for now, so `--pre` (or `uv pip install --prerelease=allow`) is
needed. The git checkout is the recommended install for development; see the
[TabArena README](https://github.com/autogluon/tabarena#readme).

## Quick start

bencheval ships a small results table to try it on: the default config of eight methods on eight
classification datasets of TabArena-v0.1, three folds each.

```python
from bencheval import BenchmarkEvaluator, load_example_results

results = load_example_results()
print(results.head(3).to_string())

evaluator = BenchmarkEvaluator(seed_column="seed")
leaderboard = evaluator.leaderboard(results)
print(leaderboard[["elo", "elo+", "elo-", "rank", "winrate", "improvability"]].round(3))
```

```text
                      method task  seed  metric_error  time_train_s  time_infer_s
0         LightGBM (default)  MIC     0      0.522140          5.77         0.205
1        ModernNCA (default)  MIC     0      0.474209         15.07         0.575
2  NeuralNetFastAI (default)  MIC     0      0.523236          9.95         0.637

                              elo   elo+   elo-   rank  winrate  improvability
method
TabPFNv2 (default)         1190.7  147.8  121.4  2.667    0.762          0.055
TabICL (default)           1156.5  215.8  130.1  2.958    0.720          0.070
ModernNCA (default)        1087.1  139.6   93.7  3.604    0.628          0.108
XGBoost (default)           994.2   70.6   77.8  4.542    0.494          0.123
LightGBM (default)          939.1   91.5   86.2  5.104    0.414          0.124
NeuralNetTorch (default)    903.6   91.2  126.4  5.458    0.363          0.179
RandomForest (default)      873.3   98.5  149.0  5.750    0.321          0.216
NeuralNetFastAI (default)   855.5   94.5  192.3  5.917    0.298          0.165
```

Eight tasks are few, which is why the intervals are wide. The table is an example and not the TabArena
leaderboard.

## The input

One results table with one row per method and task, or per method, task and seed.

| Column | Default name | Contract |
| --- | --- | --- |
| method | `method` | The name of the method. No missing value. |
| task | `task` | The name of the task. No missing value. |
| seed | none | Tells the runs of one task apart: a fold, a repeat, a seed. Name it with `seed_column=`. Without it there is one row per method and task. |
| error | `metric_error` | Numeric, lower is better, never negative and never missing. Pass `1 - AUC` for an AUC. |
| further numeric columns | `time_train_s`, `time_infer_s` | Averaged with the error and carried to the leaderboard. Required by default. `BenchmarkEvaluator(columns_to_agg_extra=None)` needs none. |

Two more rules hold for the table as a whole. No method, task and seed occurs twice. Every method has a
row for every task and seed, because a leaderboard compares methods on the same tasks.

`leaderboard` checks the table first and raises a `SchemaError` that names the column, lists the first
rows that break the contract and says how to fix them. `check_results(results, ResultsSchema(seed="seed"))`
runs the same checks on their own. An error just below 0 from rounding is set to 0 by
`evaluator.clean_data(results)`.

Every column name is an argument:

```python
renamed = results.rename(columns={"method": "model", "task": "dataset", "seed": "fold"})
BenchmarkEvaluator(method_col="model", task_col="dataset", seed_column="fold").leaderboard(renamed)
```

## Missing results

A run that failed or never happened needs a value before it is scored. `impute` gives every method a row
for every task and seed: its own result where it has one, and the result of a reference method where it
has none. The full example table has a real gap. TabICL has no result on the four regression tasks,
because the version that was run fits classification only.

```python
from bencheval import ImputationPolicy, ResultsSchema, impute, imputed_share, load_example_results

everything = load_example_results(complete=False)
policy = ImputationPolicy(reference=("RandomForest (default)",))
filled = impute(everything, policy, ResultsSchema(seed="seed"))

print(imputed_share(filled).round(2).tail(2))
gaps = filled.loc[filled["imputed"], ["method", "task", "seed", "metric_error", "impute_method"]]
print(gaps.head(2).to_string())
```

```text
method
XGBoost (default)    0.00
TabICL (default)     0.33
Name: imputed_share, dtype: float64
               method                              task  seed  metric_error           impute_method
252  TabICL (default)  Another-Dataset-on-used-Fiat-500     0    727.239271  RandomForest (default)
253  TabICL (default)  Another-Dataset-on-used-Fiat-500     1    750.200633  RandomForest (default)
```

The policy decides the stand-in:

| Field | Default | Meaning |
| --- | --- | --- |
| `reference` | `"worst"` | The methods whose result stands in, in order: the first one that has a result for the task and seed. `"worst"` takes the highest error among all methods. |
| `never_better_than_own` | `False` | The imputed error is at least the method's own mean error on the seeds of the task that ran. |
| `whole_task_above` | `None` | A method without a result on more than this share of a task's seeds has every seed of the task imputed. |

If the table has a `status` column, only rows with the status `"ok"` count as a result, so the rows of
failed runs may stay in the table.

## The output

`leaderboard` returns one row per method, indexed by the method and sorted by mean rank.

| Column | In the default output | Meaning |
| --- | --- | --- |
| `elo`, `elo+`, `elo-` | yes | The Elo rating and the distances to the bounds of its 95% bootstrap interval. |
| `rank` | always | The mean rank over tasks; 1 is best. |
| `winrate` | yes | The share of comparisons with other methods that the method wins; a tie is half a win. |
| `improvability`, `improvability+`, `improvability-` | yes | How far the method is from the best method of each task on average, between 0 and 1, and the distances to the bounds of its 95% bootstrap interval. |
| `time_train_s`, `time_infer_s` | yes | The mean over tasks of the further numeric columns. |
| `median_<column>` | yes | The median over tasks of the rank, improvability, rescaled loss, error and further numeric columns. |
| `metric_error` | `include_error=True` | The mean error over tasks. Meaningful only when all tasks have the same metric. |
| `loss_rescaled` | `include_rescaled_loss=True` | The mean error rescaled between the best and the worst method of each task. |
| `mrr` | `include_mrr=True` | The mean reciprocal rank. |
| `rank=1_count`, `rank=2_count`, `rank=3_count`, `rank>3_count` | `include_rank_counts=True` | How often the method is first, second, third or lower. |
| `baseline_advantage` | `include_baseline_advantage=True` and a baseline | The mean margin over a baseline method, between -1 and 1. |
| `relative_error` | `include_relative_error=True` and a baseline | The mean of `error / baseline_error`. |
| `skill_score` | `include_skill_score=True` and a baseline | One minus the geometric mean of `error / baseline_error`. |
| `frontier_advantage` | `include_frontier_advantage=True` | The mean margin over the best other method, between -1 and 1. |

The baseline is `baseline_method=`, or the Elo calibration method when none is given.
[The definitions page](https://github.com/autogluon/tabarena/blob/main/packages/bencheval/docs/definitions.md)
has the formula, the parameters and the defaults of every score.

## Options

Every task has the same weight, however many seeds it has. With seeds, the scores are computed per seed
and averaged over the seeds of a task. `average_seeds=True` averages a method's errors over the seeds of
a task first and scores the means.

Elo takes its options through `elo_kwargs`. A calibration method anchors the scale, and `datasets=` tells
the leaderboard the metric of every task:

```python
from bencheval import load_example_datasets

leaderboard = evaluator.leaderboard(
    filled,
    datasets=load_example_datasets(),
    elo_kwargs={"calibration_framework": "RandomForest (default)", "calibration_elo": 1000, "BOOTSTRAP_ROUNDS": 200},
)
print(leaderboard.attrs["mixed_metrics"])
```

```text
['log_loss', 'rmse', 'roc_auc']
```

The twelve tasks have three metrics, so `attrs["mixed_metrics"]` lists them, and a leaderboard with
`include_error=True` warns that the mean error adds numbers of different units. Ranks, win rates, Elo
and improvability compare methods within a task and are not affected.

A column of your own is a `LeaderboardMetric`: a key and a function from the per-task results to a named
Series indexed by method.

```python
from bencheval import LeaderboardContext, LeaderboardMetric


def near_best(ctx: LeaderboardContext) -> list:
    """The share of runs within 1% of the best error of their task."""
    per_task = ctx.results_per_task
    share = (per_task["improvability"] <= 0.01).groupby(per_task["method"]).mean()
    return [share.rename("near_best")]


leaderboard = evaluator.leaderboard(results, metrics=["elo", "winrate", LeaderboardMetric("near_best", near_best)])
print(leaderboard[["elo", "rank", "winrate", "near_best"]].round(3).head(3))
```

## More than a leaderboard

```python
from bencheval import compare_methods_per_task, rank_per_task, splits_needed

# the score of each row within its task and seed; improvability, rescaled loss and normalized error work alike
ranks = rank_per_task(results, ["task", "seed"])

# two methods against each other on every task, paired by seed
duel = compare_methods_per_task(results, method_a="TabPFNv2 (default)", method_b="LightGBM (default)")
print(duel[["task", "mean_diff_A_minus_B", "win_rate_A", "winner_by_mean"]].head(3).to_string())

# the seeds a task needs so that its mean over seeds reaches a reliability of 0.9 (Spearman-Brown)
print(splits_needed(rho=0.5, target_reliability=0.9, cap=30))
```

```text
                               task  mean_diff_A_minus_B  win_rate_A      winner_by_mean
0                               MIC            -0.046616    1.000000  TabPFNv2 (default)
1  blood-transfusion-service-center            -0.045141    1.000000  TabPFNv2 (default)
2                          credit-g             0.001091    0.666667  LightGBM (default)
9
```

The plots need the `plot` extra:

```python
from bencheval.plotting import plot_winrate_matrix

per_task = evaluator.compute_results_per_task(results, include_seed_col=True)
plot_winrate_matrix(evaluator.compute_winrate_matrix(per_task), save_path="winrate_matrix.png")
```

| Module | What it has |
| --- | --- |
| `bencheval.evaluator` | `BenchmarkEvaluator`, `LeaderboardMetric`, `LeaderboardContext` |
| `bencheval.schema` | The dataframe contracts: `ResultsSchema`, `check_results`, `check_datasets`, `check_methods`, `check_splits` |
| `bencheval.imputation` | `impute`, `ImputationPolicy`, `imputed_share`, `common_tasks` |
| `bencheval.metrics` | The scores of a row within its task: rank, improvability, rescaled loss, normalized error |
| `bencheval.elo_utils`, `bencheval.winrate_utils` | Elo and win rates |
| `bencheval.split_allocation` | How many splits each task of a benchmark gets for a compute budget |
| `bencheval.task_analysis` | Two methods compared task by task, and the agreement between seeds |
| `bencheval.plotting` | The win-rate matrix, a critical-difference diagram, one task's distribution |

`examples/plots/run_generate_custom_leaderboard.py` in the TabArena repository is a longer example.

## License

Apache-2.0. See the `LICENSE` file shipped with the distribution.
