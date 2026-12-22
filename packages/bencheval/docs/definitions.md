# Definitions

Every score bencheval computes, with its formula, its parameters and their defaults. The names in code
font are the leaderboard keys and columns, and the functions that compute them.

## Notation and weighting

`e(m, t, s)` is the error of method `m` on task `t` and seed `s`. Lower is better and no error is
negative. `M` is the number of methods and `T` the number of tasks. A seed is whatever tells the runs
of one task apart: a fold, a repeat, a random seed. Results without a seed column have one seed per task.

Every score weights tasks equally. A score is computed within a task and seed, averaged over the seeds
of the task and then averaged over the tasks, so a task with thirty seeds counts as much as a task with
three:

    score(m) = mean over t of ( mean over s of score(m, t, s) )

`leaderboard(average_seeds=True)` changes the first step. It averages `e(m, t, s)` over the seeds of a
task first and computes every score once per task on those mean errors. The default is `False`.

`compute_results_per_task(data, include_seed_col=True)` returns the table with one row per method, task
and seed and the columns `rank`, `improvability` and `loss_rescaled`. The scores below read that table.

## Rank

`rank`, `bencheval.metrics.rank_per_task`. Always on the leaderboard, which is sorted by it.

Within a task and seed the method with the lowest error has rank 1. Methods with the same error share
the average of the ranks they cover, so two methods tied for first both have 1.5.

    rank(m, t, s) = 1 + #{j : e(j, t, s) < e(m, t, s)} + ( #{j != m : e(j, t, s) = e(m, t, s)} ) / 2

The leaderboard column is the mean over seeds and then tasks. Lower is better, between 1 and `M`.

## Win rate

`winrate`, `bencheval.winrate_utils.compute_winrate`. On by default (`include_winrate`).

The share of its comparisons with other methods that a method wins. A comparison is two methods on the
same task and seed; the lower error wins and equal errors are half a win for each.

    winrate(m) = mean over j != m of ( mean over t of ( mean over s of w(m, j, t, s) ) )
    w(m, j, t, s) = 1 if e(m) < e(j), 0.5 if e(m) = e(j), else 0

On results where every method has every task and seed it follows from the mean rank:

    winrate(m) = 1 - (rank(m) - 1) / (M - 1)

Higher is better, between 0 and 1. `compute_winrate_matrix` returns the matrix of `winrate(m, j)` for
every pair, with `tie_decimals` to round the errors before comparing them.

## Elo

`elo`, `elo+`, `elo-`, `BenchmarkEvaluator.compute_elo`. On by default (`include_elo`). The options are
passed as `leaderboard(elo_kwargs={...})`.

Elo is the Bradley-Terry model on the Elo scale. Every method has a rating `R`, and the probability that
`m` beats `j` in one comparison is

    P(m beats j) = 1 / (1 + 10 ^ ((R(j) - R(m)) / SCALE))

so a difference of `SCALE` points is odds of 10 to 1. The ratings are the maximum-likelihood fit to all
comparisons of two methods on the same task and seed. A tie is half a win for each side. A comparison
on a task with `S` seeds has the weight `1 / S`, so every task has the same weight. A small ridge penalty
on the ratings (`C = 1e6` in the logistic regression) keeps them finite when one group of methods beats
another on every task; on other results it moves a rating by a few millionths of a point.

The model fixes only the differences between ratings. Without a calibration method the ratings average
`INIT_RATING`. With `calibration_framework`, all ratings are shifted so that this method has
`calibration_elo`.

The interval comes from a bootstrap over tasks: `BOOTSTRAP_ROUNDS` times, `T` tasks are drawn with
replacement and the ratings are fitted again.

    elo+ = (97.5% quantile of the bootstrap ratings) - elo
    elo- = elo - (2.5% quantile of the bootstrap ratings)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `INIT_RATING` | `1000` | The mean of the ratings without a calibration method. |
| `SCALE` | `400` | The rating difference that is odds of 10 to 1. |
| `calibration_framework` | `None` | The method whose rating is fixed. |
| `calibration_elo` | `None` | The rating of that method; `INIT_RATING` when `None`. |
| `post_calibrate` | `True` | Fit and bootstrap without the calibration method and shift the ratings afterwards, so that the interval of a method does not depend on which method is the anchor. `False` fixes the anchor in every bootstrap round, which gives it an interval of width 0. |
| `BOOTSTRAP_ROUNDS` | `100` | The number of resamples. With 1 there is no bootstrap and both interval columns are 0. |
| `bootstrap_seed` | `0` | The seed of the task resampling. |
| `include_quantiles` | `True` | Return `elo+` and `elo-`. |
| `use_bootstrap_median` | `False` | Report the median of the bootstrap ratings as `elo` in place of the fit on all tasks. |
| `use_bootstrap_median_for_quantiles` | `False` | Measure `elo+` and `elo-` from the bootstrap median in place of `elo`. |
| `clip_negative_ci` | `True` | Set a negative `elo+` or `elo-` to 0. That happens when the fit on all tasks lies outside the bootstrap interval. |
| `round_decimals` | `1` | The decimals of the three columns; `None` does not round. |
| `tie_tol` | `0.0` | Two errors tie when they differ by at most this share of the larger one. 0 ties only equal errors. |
| `solver` | `"auto"` | `"ranks"` reads each method's win total off its ranks and is linear in the number of methods; it needs every method on every task and seed. `"battles"` builds the table of pairwise comparisons and fits a logistic regression on it. `"auto"` takes the ranks when the results allow it. Both give the same ratings on complete results. |
| `solver_tol` | `None` | The tolerance of the fit on battles, `1e-10` when `None`. A value given here makes `"auto"` fit on battles. |

Two environment variables change what `"auto"` does: `TABARENA_DISABLE_FAST_ELO=1` makes it fit on
battles, and `TABARENA_LEGACY_ELO_SOLVER_TOL=1` makes it fit on battles with the tolerance `1e-4`, which
reproduces ratings published before the tolerance was tightened.

## Improvability

`improvability`, `improvability+`, `improvability-`, `bencheval.metrics.improvability_per_task`. On by
default (`include_improvability`).

How far a method is from the best method of the task, as a share of its own error:

    improvability(m, t, s) = 1 - min over j of e(j, t, s) / e(m, t, s)

It is 0 for the best method and approaches 1 as the error grows. A method with an error of 0 is the best
of its task and has 0. The leaderboard column is the mean over seeds and then tasks; lower is better.
TabArena shows it in percent.

The interval is a bootstrap over tasks with 100 resamples and the seed 0
(`bencheval.evaluator.IMPROVABILITY_BOOTSTRAP_ROUNDS`):

    improvability+ = (97.5% quantile of the bootstrap means) - improvability
    improvability- = improvability - (2.5% quantile of the bootstrap means)

## Rescaled loss and normalized error

`loss_rescaled`, `bencheval.metrics.rescaled_loss_per_task`. Off by default (`include_rescaled_loss`).

    loss_rescaled(m, t, s) = (e(m) - best) / (worst - best)

with the best and the worst error of the task and seed. It is 0 for the best method and 1 for the worst,
and 0 for every method of a task where all errors are equal. It depends on which methods are on the
leaderboard: one very bad method compresses all the others towards 0.

`bencheval.metrics.normalized_error_per_task` replaces the worst error by a baseline and is not a
leaderboard column:

    normalized_error(m, t, s) = clip( (e(m) - best) / max(baseline - best, 1e-5), 0, 1 )

The baseline is the median error of the task and seed, or with `baseline="name"` the error of that
method. Every method at or behind the baseline has 1.

## Scores against a baseline

These three need `baseline_method`, or an Elo `calibration_framework`, and are left out without one.
`b(t, s)` is the error of the baseline.

`baseline_advantage`, off by default (`include_baseline_advantage`). The signed margin over the
baseline, between -1 and 1; higher is better and the baseline has 0. Both errors 0 gives 0.

    baseline_advantage(m, t, s) = (b - e(m)) / max(b, e(m))

`relative_error`, off by default (`include_relative_error`). Below 1 is better than the baseline. A
positive error against a baseline error of 0 is infinite, and 0 against 0 is 1.

    relative_error(m, t, s) = e(m) / b

`leaderboard(relative_error_kwargs={...})` takes `agg` (`"mean"` by default, or `"gmean"` for the
geometric mean over tasks) and `use_optimal` (`False` by default; `True` divides by the best error of
the task in place of the baseline's).

`skill_score`, off by default (`include_skill_score`). Positive is better than the baseline, which has 0.

    skill_score(m) = 1 - geometric mean over t of ( mean over s of relative_error(m, t, s) )

## Frontier advantage

`frontier_advantage`, off by default (`include_frontier_advantage`). The signed margin over the best
other method, between -1 and 1; higher is better.

    frontier_advantage(m, t, s) = (f - e(m)) / max(f, e(m)),   f = min over j != m of e(j, t, s)

It is positive only for the single best method of a task, where it is the margin over the runner-up. For
every other method it is the negative of the improvability. A method that wins by a wide margin scores
higher than one that wins narrowly, which rank and improvability do not show.

## Reciprocal rank and rank counts

`mrr`, off by default (`include_mrr`). The mean over seeds and then tasks of `1 / rank(m, t, s)`. Higher
is better, and 1 is a method that is first everywhere.

`rank_counts`, off by default (`include_rank_counts`), gives the columns `rank=1_count`, `rank=2_count`,
`rank=3_count` and `rank>3_count`: how often the method is first, second, third or lower. A position that
tied methods cover is split equally among them. A task's counts are averaged over its seeds and summed
over tasks, so the four counts of a method add up to `T`.

## Means and medians

The leaderboard also has the mean over tasks of the error (`metric_error`, with `include_error=True`)
and of every further numeric column (`time_train_s` and `time_infer_s` by default), and
`median_<column>`: the median over tasks of each task's mean.

A mean error over tasks with different metrics adds numbers of different units, such as `1 - AUC` and an
RMSE. Pass `leaderboard(datasets=...)` with one row per task and a `metric` column: the result's
`attrs["mixed_metrics"]` then lists the metrics when there is more than one, and `include_error=True`
warns.

## Missing results

`bencheval.imputation.impute(data, policy, schema)` gives every method a row for every task and seed.
A run has a result when its row has an error and, with a `status` column, the status `"ok"`. Every other
run takes the row of a stand-in: the error and the further numeric columns of the reference's run on the
same task and seed. A method never stands in for itself.

| Field of `ImputationPolicy` | Default | Meaning |
| --- | --- | --- |
| `reference` | `"worst"` | The methods whose result stands in, in order: the first one with a result for the task and seed. `"worst"` takes the result with the highest error among all methods. |
| `never_better_than_own` | `False` | The imputed error is at least the method's own mean error on the seeds of the task that ran. |
| `whole_task_above` | `None` | A method without a result on more than this share of a task's seeds has every seed of the task imputed. |

The output has the columns `imputed` and `impute_method`. A run that no reference could fill keeps a
missing error, and `check_results` rejects the table. `imputed_share` gives the share of imputed rows per
method, and `common_tasks` the tasks on which nothing is imputed.

## How many seeds a task needs

`bencheval.split_allocation`.

`splits_needed(rho, target_reliability, cap)` is the Spearman-Brown formula. If `rho` is the mean
correlation between two seeds of a task, the mean over `k` seeds has the reliability
`k rho / (1 + (k - 1) rho)`, and it reaches the target `tau` with

    k = ceil( tau (1 - rho) / (rho (1 - tau)) )

seeds, at least 1 and at most `cap`. `stability_rule_counts` applies it to every task, with `rho` the mean
Spearman correlation between the methods' ranks on two seeds and a `target_reliability` of 0.8.

`cost_weighted_path` spends a compute budget where it reduces noise most. It starts from one seed per
task and repeatedly adds the seed with the largest

    gain(t) = sigma(t)^2 / ( n(t) (n(t) + 1) c(t) )

where `sigma(t)` is the standard deviation over seeds of the methods' normalized ranks on the task
(`split_noise`), `n(t)` the seeds the task has so far and `c(t)` the compute of its next seed
(`split_costs`). `bootstrap_disagreement` scores an allocation by how much two independent draws of the
allocated seeds disagree on the methods' harmonic mean ranks.

## Two methods on one task

`bencheval.task_analysis.compare_methods_per_task` pairs two methods by seed on every task. With
`d(s) = e(A, s) - e(B, s)` over the `n` seeds of a task it reports the mean, median and standard
deviation of each method's error and of `d`, the share of seeds A wins, ties and loses, and

    z = mean(d) / ( std(d) / sqrt(n) )

with the sample standard deviation (`zscore_ddof=1`). The z-score is missing with fewer than two seeds
and when the differences are equal up to rounding, and it is unstable with few seeds.

`pairwise_seed_agreement` measures how often the seeds of a task agree on which of two methods is
better. For a pair, `p` is the share of seeds where the first has the lower error, and the agreement is
`max(p, 1 - p)`: 1 when every seed orders the two the same way and 0.5 when the seeds are split. The
task's value is the mean over all pairs of methods.
