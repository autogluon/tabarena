Custom C++ metric kernels for fast scoring, single-threaded:

- **ROC AUC** (`roc_auc_score`): radix sort on the 23-bit mantissa of floats in range [1,2). Scores closer than
  2^-23 tie. The ensemble simulation of the legacy arenas uses it.
- **Exact ROC AUC** (`roc_auc_score_exact`): radix sort on all 31 bits of a non-negative float32, so scores tie
  only when they are equal and the value is that of `sklearn.metrics.roc_auc_score`. The task scorer of
  TabArena-v0.2 (`tabarena.metrics.task_scorer`) uses it.
- **RMSE**: fused single-pass `sqrt(mean((a-b)^2))` (numpy needs three passes and two temporaries).

## Compile

To compile, run `./compile.sh`. The `CppMetrics` class in `__init__.py` calls the compile script when the
`cpp_metrics.so` file does not exist or is older than `cpp_metrics.cpp` or `compile.sh`.

## Changes vs the reference (sklearn) implementations
 - No support for `sample_weights` to make implementation more efficient. The task scorer computes a weighted
   metric with numpy instead.
 - Return type of `double` for enhanced precision.
