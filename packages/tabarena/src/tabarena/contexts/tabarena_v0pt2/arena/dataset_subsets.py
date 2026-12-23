"""The dataset subsets of TabArena-v0.2: the parts of its datasets a leaderboard is also read on.

Each subset is a rule over the facts of the datasets (one row per dataset, see
:func:`tabarena.contexts.tabarena_v0pt2.dataset_subsets.dataset_facts`), with its threshold in the rule. A new
dataset joins the subsets it belongs to without an edit here, and a subset is the same datasets for every method.

How this file stays in order:

- A key is ``<section>-<level>`` (``rows-small``, ``temporal-gap``), and a subset states its threshold in ``about``.
- A subset is official from :data:`OFFICIAL_AT` datasets on. One below it stays listed, needs data, and gets no
  leaderboard by default.
- A subset is also what a pipeline step acts on: the element names its key (``acts_on``), and an entrant that
  changes the step runs on that subset alone. A subset that only serves this has ``board=False``.
- Crosses of two subsets are not free: the two size limits crossed with the split kind and with the task type are
  the whole list (:data:`CROSSES`).
- The facts the rules read are declared by Data Foundry or measured from the rows; the rules, thresholds, labels
  and crosses are TabArena's.

``python -P -m tabarena.contexts.tabarena_v0pt2.dataset_subsets`` lists every subset with its datasets on the
arena's release.
"""

from __future__ import annotations

from tabarena.contexts.tabarena_v0pt2.dataset_subsets import DatasetSubset, SubsetCatalog, cross

OFFICIAL_AT = 10
"""The datasets a subset needs for a leaderboard of its own."""
STANDARD_METRICS = ("roc_auc", "log_loss", "rmse", "rmsle", "mae", "mse", "r2")
"""The metrics that are not specific to a dataset."""
DECISION_METRICS = (
    "cost_matrix",
    "hierarchical_balanced_accuracy",
    "normalized_early_detection_utility",
    "net_revenue_at_cost",
)
"""The metrics whose score depends on a cut-off, so tuning the decision threshold can gain."""
OTHER_FEATURE_KINDS = ("n_categorical", "n_datetime", "n_text", "n_smiles", "n_spectrum")


def _classification(f):
    return f.problem_type != "regression"


def _regression(f):
    return f.problem_type == "regression"


def _temporal(f):
    return f.split_kind == "temporal"


def _grouped(f):
    return f.split_kind == "grouped"


def _domain(key: str, label: str, *domains: str) -> DatasetSubset:
    return DatasetSubset(f"domain-{key}", label, "Domain", lambda f: f.domain.isin(domains), about=", ".join(domains))


TASK = (
    DatasetSubset("task-binary", "Binary classification", "Task", lambda f: f.problem_type == "binary"),
    DatasetSubset("task-multiclass", "Multiclass classification", "Task", lambda f: f.problem_type == "multiclass"),
    DatasetSubset("task-regression", "Regression", "Task", _regression),
)
SPLIT = (
    DatasetSubset(
        "split-iid", "Random (IID) splits", "Split", lambda f: f.split_kind == "iid", "random or stratified outer folds"
    ),
    DatasetSubset("grouped", "Grouped splits", "Split", _grouped, "the test rows come from groups unseen in training"),
    DatasetSubset("temporal", "Temporal splits", "Split", _temporal, "train before test in time"),
)
GROUPED = (
    DatasetSubset(
        "grouped-label-per-group",
        "One label per group",
        "Grouped data",
        lambda f: _grouped(f) & (f.group_labels == "per_group"),
        "the release declares one label per group, such as a patient's diagnosis over repeated samples",
        group="Label",
    ),
    DatasetSubset(
        "grouped-label-per-row",
        "Labels vary within a group",
        "Grouped data",
        lambda f: _grouped(f) & (f.group_labels == "per_sample"),
        "the release declares a label per row",
        group="Label",
    ),
    DatasetSubset(
        "grouped-context",
        "Predictions may use the whole group",
        "Grouped data",
        lambda f: f.grouping_context == "all_rows",
        "the test rows of a group come together and the group's aggregates are features",
        group="Prediction",
    ),
)
TEMPORAL = (
    DatasetSubset(
        "temporal-gap",
        "With a gap before the test window",
        "Temporal data",
        lambda f: _temporal(f) & f.has_gap,
        "the splits leave a gap between the last train time and the test window",
        group="Gap",
    ),
    DatasetSubset(
        "temporal-no-gap",
        "Test window right after training",
        "Temporal data",
        lambda f: _temporal(f) & ~f.has_gap,
        group="Gap",
    ),
    DatasetSubset(
        "temporal-ahead-month",
        "Up to a month ahead",
        "Temporal data",
        lambda f: _temporal(f) & (f.reach_days <= 32),
        "the gap plus the test window is at most 32 days",
        group="How far past training the test reaches",
    ),
    DatasetSubset(
        "temporal-ahead-months",
        "One to four months ahead",
        "Temporal data",
        lambda f: _temporal(f) & (f.reach_days > 32) & (f.reach_days <= 123),
        "the gap plus the test window is 33 to 123 days",
        group="How far past training the test reaches",
    ),
    DatasetSubset(
        "temporal-ahead-long",
        "More than four months ahead",
        "Temporal data",
        lambda f: _temporal(f) & (f.reach_days > 123),
        "the gap plus the test window is above 123 days",
        group="How far past training the test reaches",
    ),
)
SIZE = (
    DatasetSubset("rows-tiny", "Up to 1k train rows", "Size", lambda f: f.n_train_max <= 1_000, group="Train rows"),
    DatasetSubset(
        "rows-small", "1k to 10k train rows", "Size", lambda f: f.n_train_max.between(1_001, 10_000), group="Train rows"
    ),
    DatasetSubset(
        "rows-medium",
        "10k to 100k train rows",
        "Size",
        lambda f: f.n_train_max.between(10_001, 100_000),
        group="Train rows",
    ),
    DatasetSubset(
        "rows-large",
        "Over 100k train rows",
        "Size",
        lambda f: f.n_train_max > 100_000,
        "the sampler caps a task at 1M train rows",
        group="Train rows",
    ),
    DatasetSubset(
        "cols-tiny",
        "Up to 10 columns",
        "Size",
        lambda f: f.width <= 10,
        "the columns the default pipeline hands a model",
        group="Columns after the default pipeline",
    ),
    DatasetSubset(
        "cols-small",
        "11 to 100 columns",
        "Size",
        lambda f: f.width.between(11, 100),
        group="Columns after the default pipeline",
    ),
    DatasetSubset(
        "cols-medium",
        "101 to 1,000 columns",
        "Size",
        lambda f: f.width.between(101, 1_000),
        group="Columns after the default pipeline",
    ),
    DatasetSubset(
        "cols-large",
        "Over 1,000 columns",
        "Size",
        lambda f: f.width > 1_000,
        group="Columns after the default pipeline",
    ),
)
FEATURES = (
    DatasetSubset(
        "features-numerical",
        "Only numerical columns",
        "Features",
        lambda f: f[list(OTHER_FEATURE_KINDS)].sum(axis=1) == 0,
        "no categorical, datetime, text, SMILES or spectrum column",
    ),
    DatasetSubset(
        "features-categorical",
        "Mostly categorical columns",
        "Features",
        lambda f: f.n_categorical / f.n_features >= 0.5,
        "at least half the raw columns are categorical",
    ),
    DatasetSubset(
        "features-binary",
        "Mostly binary columns",
        "Features",
        lambda f: f.n_two_valued / f.n_columns >= 0.5,
        "at least half the raw columns take two values",
    ),
    DatasetSubset(
        "features-high-cardinality",
        "Categoricals with many levels",
        "Features",
        lambda f: f.n_high_cardinality > 0,
        "a categorical column with more than 50 levels",
    ),
    DatasetSubset(
        "features-datetime",
        "Date or time columns",
        "Features",
        lambda f: f.n_datetime > 0,
        "at least one datetime column",
    ),
    DatasetSubset(
        "features-missing",
        "Many missing values",
        "Features",
        lambda f: f.missing_cell_share >= 0.05,
        "at least 5% of the feature cells are missing",
    ),
)
MODALITY = (
    DatasetSubset("modality-text", "Free-text columns", "Modality", lambda f: f.n_text > 0, "a text column"),
    DatasetSubset("modality-molecules", "Molecules (SMILES)", "Modality", lambda f: f.n_smiles > 0, "a SMILES column"),
    DatasetSubset("modality-spectra", "Spectra", "Modality", lambda f: f.n_spectrum > 0, "a spectrum block"),
)
TARGET = (
    DatasetSubset(
        "clf-balanced",
        "Similar class sizes",
        "Target",
        lambda f: (
            _classification(f) & (f.minority_share * f.n_classes >= 0.5) & (f.majority_share * f.n_classes <= 1.5)
        ),
        "every class holds 0.5 to 1.5 times an equal share (1/k): 25% to 75% for two classes, 17% to 50% for three",
        group="Classification",
    ),
    DatasetSubset(
        "clf-imbalanced",
        "Rare class under 5%",
        "Target",
        lambda f: _classification(f) & (f.minority < 0.05),
        "the rarest class is below 5% of the rows",
        group="Classification",
    ),
    DatasetSubset(
        "clf-many-classes", "Five or more classes", "Target", lambda f: f.n_classes >= 5, group="Classification"
    ),
    DatasetSubset(
        "reg-skewed",
        "Skewed target",
        "Target",
        lambda f: _regression(f) & (f.target_skew.abs() > 2),
        "the absolute skewness of the target is above 2",
        group="Regression",
    ),
    DatasetSubset(
        "reg-zero-inflated",
        "Mostly-zero target",
        "Target",
        lambda f: _regression(f) & (f.target_zero_share >= 0.3),
        "at least 30% of the targets are 0 (claims, counts, revenue)",
        group="Regression",
    ),
)
METRIC = (
    DatasetSubset(
        "metric-proba",
        "Calibrated probabilities",
        "Metric",
        lambda f: f.metric == "log_loss",
        "log loss",
        group="What the metric rewards",
    ),
    DatasetSubset(
        "metric-decision",
        "Score depends on a cut-off",
        "Metric",
        lambda f: f.metric.isin(DECISION_METRICS),
        "the score depends on a cut-off: cost matrix, balanced accuracy, net revenue at a cost, early-detection utility",
        group="What the metric rewards",
    ),
    DatasetSubset(
        "metric-dataset-specific",
        "Dataset-specific metric",
        "Metric",
        lambda f: ~f.metric.isin(STANDARD_METRICS),
        "anything but ROC AUC, log loss, RMSE, RMSLE, MAE, MSE or R²",
        group="Which metric",
    ),
    DatasetSubset(
        "metric-weighted",
        "Rows weighted in the score",
        "Metric",
        lambda f: f.has_sample_weight | f.has_unit,
        "sample or unit weights in the metric",
        group="What is counted",
    ),
    DatasetSubset(
        "metric-per-group",
        "Groups count equally in the score",
        "Metric",
        lambda f: (f.prediction_unit != "row") | f.has_unit | f.metric.str.startswith("mean_group"),
        "one prediction per group, unit weights or a metric averaged over groups",
        group="What is counted",
    ),
)
DOMAIN = (
    _domain("business", "Business & marketing", "business & marketing"),
    _domain("medical", "Medical & healthcare", "medical & healthcare"),
    _domain("finance", "Finance", "finance"),
    _domain("insurance", "Insurance", "insurance"),
    _domain("chemistry", "Chemistry & materials", "chemistry & material science"),
    _domain("biology", "Biology & life sciences", "biology & life sciences"),
    _domain("environment", "Environment & climate", "environmental science & climate"),
    _domain("industry", "Industry & manufacturing", "industry & manufacturing"),
    _domain("other", "Other domains", "social science", "education", "physics & astronomy", "technology & internet"),
    _domain(
        "science",
        "Natural sciences (all)",
        "chemistry & material science",
        "biology & life sciences",
        "physics & astronomy",
        "environmental science & climate",
    ),
)

# What a step can change: the tasks a calibration or a decision rule can move the error of. They decide where an
# entrant that changes such a step runs, and have no leaderboard of their own.
POST = (
    DatasetSubset(
        "can-calibrate",
        "A temperature can change the error",
        "Post-processing",
        lambda f: f.can_calibrate,
        "classification tasks whose metric reads probabilities as values, not their order alone",
        board=False,
    ),
    DatasetSubset(
        "can-threshold",
        "A decision threshold can change the error",
        "Post-processing",
        lambda f: f.can_threshold,
        "binary tasks whose metric takes labels; fewer than metric-decision, whose other metrics pick the cut-off "
        "themselves or have several classes",
        board=False,
    ),
)

# The two size limits a method is often built for, and the only crosses of the catalog: each limit with the split
# kind and with the task type.
SIZE_LIMITS = (
    DatasetSubset(
        "small-data",
        "Small data (≤10k rows, ≤500 columns)",
        "Size limits",
        lambda f: (f.n_train_max <= 10_000) & (f.width <= 500),
        "at most 10,000 train rows and 500 columns after the default pipeline",
    ),
    DatasetSubset(
        "large-data",
        "Large data (>100k rows)",
        "Size limits",
        lambda f: f.n_train_max > 100_000,
        "over 100,000 train rows",
    ),
)
CROSSES = tuple(
    cross(limit, other, key=f"{limit.key}-{name}")
    for limit in SIZE_LIMITS
    for name, other in zip(
        ("iid", "grouped", "temporal", "binary", "multiclass", "regression"), (*SPLIT, *TASK), strict=False
    )
)

DATASET_SUBSETS = SubsetCatalog(
    (
        *TASK,
        *SPLIT,
        *GROUPED,
        *TEMPORAL,
        *SIZE,
        *FEATURES,
        *MODALITY,
        *TARGET,
        *METRIC,
        *POST,
        *DOMAIN,
        *SIZE_LIMITS,
        *CROSSES,
    ),
    official_at=OFFICIAL_AT,
)
"""Every dataset subset of TabArena-v0.2."""
