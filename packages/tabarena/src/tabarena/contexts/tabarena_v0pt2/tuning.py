"""The default, tuned and ensembled entries of a method, simulated from its stored records.

A method runs the same ordered configs on every split. Two tuning views read them. tuned@K tries the first K
configs. tuned@T tries configs in order while the seconds they were charged fit a time budget of the task, so it
sits next to a system that got the same budget. A failed config stays in a view with the seconds it used, and no
other config stands in for it.

Each view has two entries. The tuned entry is the tried config with the lowest validation error, with the errors
of its own record. The ensembled entry is a greedy ensemble of the tried configs, selected and scored by
:class:`~tabarena.simulation.task_scored.TaskScoredEnsembleScorer`. Only configs that validated the same rows
are compared: those of the array group of the lowest config on the split.

An entry states its ``kind``, a model or a system, and its ``tags``: the pipeline elements of its records that are
not those of the arena's config (:func:`arena_pipeline`), for a system not the default ones of a system, and
``refit`` when one refit predicted the test rows. An ensembled entry has the tags of its members.

The times of an entry come from the time measures of its records (:func:`tabarena.store.source.record_times`).
Every tried config was trained: the default entry trained the first config, a tuned and an ensembled entry
trained every tried config. The predicting configs are the default, the chosen config of a tuned entry, and
the members of an ensembled entry. The feature steps count once per entry, on either side, because the configs
of a method read the same features. So:

- ``time_to_deploy_s``: the features on the train rows once, the fit clock of every trained config without
  its features (its model fit and post-processing; for a config that ended at a time limit, its budget), and for an
  ensembled entry the seconds that selected the ensemble and fitted its post-processing.
- ``time_infer_s``: the features on the test rows once, and the model predict of every predicting config.
- ``time_end_to_end_s``: the two, raw rows in and predictions out.
- ``time_final_fit_s``: the final fit of the predicting configs, what the deployed predictor needs without
  validation and tuning.
- ``time_model_fit_s``, ``time_model_fit_sequential_s`` and ``time_post_s``: the sums over the trained configs;
  ``time_features_fit_s``, ``time_features_predict_s`` and ``time_model_predict_s``: the parts of the two above.
  ``time_post_s`` is the fit of the calibration and the decision rule, in the run or on its stored predictions, and
  for an ensembled entry the seconds of the ensemble too.
- ``time_machine_s``: the machine time of the trained configs, harness and warm-up included. It is measured and
  kept, and no leaderboard or page shows it.

The costs (``cost_to_deploy_usd``, ``cost_infer_usd``, ``cost_end_to_end_usd``) are the same seconds, each times
the spot price of the machine of its record (:mod:`~tabarena.contexts.tabarena_v0pt2.arena.prices`), and the stored
seconds of cached features times the price of the machine that computed them. The seconds of the ensemble have the
price of the machine of its heaviest member. A record of a machine the table does not know leaves the cost missing.

The seconds of a post-processing that was fitted on stored predictions were measured once, when the results were
packed (:mod:`tabarena.store.post_hoc`). Those of an ensemble are measured when the entry is computed, so they differ a
little from one evaluation to the next.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tabarena.contexts.tabarena_v0pt2.arena.prices import feature_usd_per_hour, usd_per_hour
from tabarena.store.source import RecordSource, repository_of, sides_of

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from data_foundry.task import TaskSpec

    from tabarena.contexts.tabarena_v0pt2.run_config import RunConfig
    from tabarena.pipeline import Pipeline

ENSEMBLE_SIZE = 40
"""The greedy selection steps of an ensembled entry, as in TabArena-v0.1."""
SPLIT = ["dataset", "repeat", "outer_fold"]
COLUMNS = (
    "method",
    "base_method",
    "variant",
    "view",
    "kind",
    "dataset",
    "fold",
    "repeat",
    "outer_fold",
    "metric_error",
    "metric_error_val",
    "time_to_deploy_s",
    "time_infer_s",
    "time_end_to_end_s",
    "time_features_fit_s",
    "time_model_fit_s",
    "time_model_fit_sequential_s",
    "time_final_fit_s",
    "time_post_s",
    "time_features_predict_s",
    "time_model_predict_s",
    "time_machine_s",
    "cost_to_deploy_usd",
    "cost_infer_usd",
    "cost_end_to_end_usd",
    "charged_s",
    "status",
    "complete",
    "config",
    "n_tried",
    "n_failed",
    "n_missing",
    "n_other_group",
    "n_members",
    "exit_causes",
    "tags",
)
"""The columns of :meth:`Tuner.entries`: the result columns, the times and costs, then what the entry was made of."""
FIT_SIDE = (
    "time_to_deploy_s",
    "time_features_fit_s",
    "time_model_fit_s",
    "time_model_fit_sequential_s",
    "time_post_s",
    "time_machine_s",
    "cost_to_deploy_usd",
)
"""The times and costs of an entry that its trained configs give, a failed one too."""
PREDICT_SIDE = (
    "time_infer_s",
    "time_final_fit_s",
    "time_features_predict_s",
    "time_model_predict_s",
    "cost_infer_usd",
)
"""The times and costs of an entry that its predicting configs give; missing for an entry without one."""
TRAJECTORY_KS = (2, 5, 10, 20)
"""The config counts a tuning trajectory is drawn over after the default; the count a method runs ends it."""
TAG_SEPARATOR = "; "
"""What stands between the tags of an entry."""


def join_tags(tags: Iterable[Iterable[str]]) -> str:
    """The tags of some records as one sorted text, each tag once."""
    return TAG_SEPARATOR.join(sorted({tag for held in tags for tag in held}))


def split_tags(tags: str) -> list[str]:
    """The tags of an entry, from the text :func:`join_tags` made."""
    return [tag for tag in tags.split(TAG_SEPARATOR) if tag]


def view_name(k: int | None) -> str:
    """The name of a tuning view: ``K`` configs, or the time budget."""
    return "T" if k is None else str(k)


def trajectory_ks(planned: int, ks: Iterable[int] = TRAJECTORY_KS) -> list[int]:
    """The config counts of the tuning trajectory of a method that runs ``planned`` configs.

    The counts of ``ks`` below ``planned``, then ``planned``. Empty for a method with one config: its
    trajectory is its default.
    """
    return [] if planned < 2 else sorted({k for k in ks if 1 < k < planned} | {planned})


def entry_name(method: str, variant: str, view: str = "") -> str:
    """The name of an entry on the leaderboard, such as ``RealMLP (tuned@25 + ensemble)``."""
    if variant == "default":
        return f"{method} (default)"
    return f"{method} (tuned@{view}{' + ensemble' if variant == 'tuned_ensemble' else ''})"


def entry_parts(entry: str, method: str) -> tuple[str, str]:
    """The variant and the tuning view of an entry of ``method``, as :func:`entry_name` took them.

    Raises:
        ValueError: ``entry`` is not the name of an entry of ``method``.
    """
    if entry == f"{method} (default)":
        return "default", ""
    for variant, end in (("tuned_ensemble", " + ensemble)"), ("tuned", ")")):
        start = f"{method} (tuned@"
        if (
            entry.startswith(start)
            and entry.endswith(end)
            and entry_name(method, variant, entry[len(start) : -len(end)]) == entry
        ):
            return variant, entry[len(start) : -len(end)]
    raise ValueError(f"{entry!r} is not an entry of {method!r}.")


def split_position(spec: TaskSpec, repeat: int, fold: int) -> int:
    """The position of an outer split among the splits of its task, ordered by repeat and fold."""
    return sorted((facts.repeat, facts.fold) for facts in spec.split_facts).index((repeat, fold))


def tried(
    attempts: pd.DataFrame, planned: int, *, k: int | None = None, budget_s: float | None = None
) -> tuple[pd.DataFrame, list[int]]:
    """The configs a tuning run of one split tries, and the configs it would try that have no record yet.

    Args:
        attempts: The governing records of one method on one split (:meth:`RecordSource.attempts`).
        planned: The configs the method runs on every split, counted from the default.
        k: Try the first ``k`` configs.
        budget_s: Try configs in order while the seconds they were charged fit this budget. The default is
            always tried.

    Returns:
        The rows of the tried configs in order, and the positions without a record. A view with a time budget
        stops at the first config without a record, because what it would have been charged is not known.

    Raises:
        ValueError: Neither or both of ``k`` and ``budget_s`` are given.
    """
    if (k is None) == (budget_s is None):
        raise ValueError("a tuning view has a config count or a time budget, one of the two.")
    by_config = attempts.set_index("config").sort_index()
    wanted = range(min(k, planned)) if k is not None else range(planned)
    kept, missing, used = [], [], 0.0
    for config in wanted:
        if config not in by_config.index:
            missing.append(config)
            if budget_s is not None:
                break
            continue
        charged = float(by_config.loc[config, "charged_s"])
        if budget_s is not None and config > 0 and used + charged > budget_s:
            break
        used += charged
        kept.append(config)
    return by_config.loc[kept].reset_index(), missing


def _first(values: pd.Series) -> tuple[float, int | None]:
    """The first value of a column that is not missing, and its position; ``0.0`` and ``None`` without one."""
    held = values.reset_index(drop=True).dropna()
    return (float(held.iloc[0]), int(held.index[0])) if len(held) else (0.0, None)


def _total(values: pd.Series) -> float:
    """The sum of a column, missing when every value is."""
    return float(values.sum(min_count=1))


def _cost(seconds: pd.Series, prices: pd.Series) -> float:
    """The cost of some seconds, each at the price of its row; missing when one priced row has no price."""
    return float((seconds.to_numpy() * prices.to_numpy()).sum() / 3600.0)


def _feature_cost(row: pd.Series, clock: str, features: float) -> float:
    """The cost of the feature steps of one record on a clock: the stored seconds of cached steps at the price of
    the machine that computed them, and the seconds the item spent itself at the price of its own machine.
    """
    cached = {kind: float(row[f"cached_{clock}_{kind}_s"]) for kind in ("cpu", "gpu")}
    own = max(features - sum(cached.values()), 0.0)
    cost = sum(seconds * feature_usd_per_hour(kind) for kind, seconds in cached.items())
    return (cost + own * float(row.usd_per_hour)) / 3600.0


def _trained(rows: pd.DataFrame) -> dict:
    """The fit-side times and costs of an entry: :data:`FIT_SIDE`, from the records of its trained configs."""
    if rows.empty:
        return dict.fromkeys(FIT_SIDE, np.nan)
    features, at = _first(rows.time_features_fit_s)
    rest = rows.fit_charged_s - rows.time_features_fit_s.fillna(0.0)
    cost = 0.0 if at is None else _feature_cost(rows.iloc[at], "fit", features)
    return {
        "time_to_deploy_s": features + float(rest.sum()),
        "time_features_fit_s": features,
        "time_model_fit_s": _total(rows.time_model_fit_s),
        "time_model_fit_sequential_s": _total(rows.time_model_fit_sequential_s),
        "time_post_s": _total(rows.time_post_s),
        "time_machine_s": _total(rows.time_machine_s),
        "cost_to_deploy_usd": cost + _cost(rest, rows.usd_per_hour),
    }


def _predicting(used: pd.DataFrame) -> dict:
    """The predict-side times and costs of an entry: :data:`PREDICT_SIDE`, from its predicting configs."""
    features, at = _first(used.time_features_predict_s)
    cost = 0.0 if at is None else _feature_cost(used.iloc[at], "predict", features)
    model = used.time_model_predict_s
    return {
        "time_infer_s": features + float(model.sum()),
        "time_final_fit_s": _total(used.time_final_fit_s),
        "time_features_predict_s": features,
        "time_model_predict_s": float(model.sum()),
        "cost_infer_usd": cost + _cost(model, used.usd_per_hour),
    }


def _row(method: str, variant: str, view: str, split: dict, rows: pd.DataFrame, missing: int, **values: Any) -> dict:
    """One entry of one split, made of the records in ``rows``."""
    name = {"method": entry_name(method, variant, view), "base_method": method, "variant": variant, "view": view}
    facts = {
        "metric_error": np.nan,
        "metric_error_val": np.nan,
        **_trained(rows),
        **dict.fromkeys(PREDICT_SIDE, np.nan),
        "charged_s": float(rows.charged_s.sum()),
        "status": "failed" if len(rows) else "missing",
        "complete": missing == 0,
        "config": -1,
        "n_tried": len(rows),
        "n_failed": int((rows.status != "ok").sum()),
        "n_missing": missing,
        "n_other_group": 0,
        "n_members": 0,
        "exit_causes": ",".join(sorted(set(rows.exit_cause.dropna()))),
        "tags": join_tags(rows.tags),
    }
    row = name | split | facts | values
    row["time_end_to_end_s"] = row["time_to_deploy_s"] + row["time_infer_s"]
    row["cost_end_to_end_usd"] = row["cost_to_deploy_usd"] + row["cost_infer_usd"]
    return row


def _own(chosen: pd.DataFrame) -> dict:
    """The entry values of one finished config, the one row of ``chosen``: its errors, and it as the predicting one."""
    record = chosen.iloc[0]
    return {
        "metric_error": record.test_error,
        "metric_error_val": record.val_error,
        **_predicting(chosen),
        "config": int(record.config),
        "n_members": 1,
        "status": "ok",
        "tags": join_tags([record.tags]),
    }


def _default(method: str, split: dict, rows: pd.DataFrame) -> dict:
    """The default entry of one split: the first config alone."""
    first = rows[rows.config == 0]
    done = first[first.status == "ok"]
    return _row(method, "default", "", split, first, int(first.empty), **(_own(done.iloc[:1]) if len(done) else {}))


def _with_ensemble_fit(row: dict, seconds: float, price: float) -> dict:
    """An ensembled entry with the seconds that selected its ensemble and fitted its post-processing, at an hourly
    price.
    """
    added = dict.fromkeys(("time_post_s", "time_to_deploy_s", "time_end_to_end_s"), float(seconds))
    added |= dict.fromkeys(("cost_to_deploy_usd", "cost_end_to_end_usd"), float(seconds) * price / 3600.0)
    return row | {name: row[name] + more for name, more in added.items()}


def _tuned(
    method: str, view: str, split: dict, rows: pd.DataFrame, missing: int, in_group: set[int], ensemble: Any
) -> list[dict]:
    """The tuned and the ensembled entry of one split under one view."""
    done = rows[rows.status == "ok"]
    compared = done[done.config.isin(in_group)]
    other = {"n_other_group": len(done) - len(compared)}
    if compared.empty:
        return [_row(method, variant, view, split, rows, missing, **other) for variant in ("tuned", "tuned_ensemble")]
    validated = compared.dropna(subset=["val_error"])
    # the lowest validation error, and the earlier config on a tie; without any validation the first one stands
    best = (validated.sort_values(["val_error", "config"], kind="stable") if len(validated) else compared).iloc[:1]
    picked = _own(best) | other
    mixed = ensemble(split["dataset"], split["fold"], list(compared.framework))
    if mixed is None:  # no stored arrays to mix: the tuned config stands
        return [_row(method, variant, view, split, rows, missing, **picked) for variant in ("tuned", "tuned_ensemble")]
    used = compared[compared.framework.isin(mixed["members"])]
    blended = {
        "metric_error": mixed["metric_error"],
        "metric_error_val": mixed["metric_error_val"],
        **_predicting(used),
        "config": int(compared[compared.framework == mixed["post_of"]].config.iloc[0]),
        "n_members": len(used),
        "status": "ok",
        "tags": join_tags(used.tags),
    }
    ensembled = _row(method, "tuned_ensemble", view, split, rows, missing, **blended, **other)
    heaviest = compared[compared.framework == mixed["post_of"]].iloc[0]
    return [
        _row(method, "tuned", view, split, rows, missing, **picked),
        _with_ensemble_fit(ensembled, mixed["fit_s"], heaviest.usd_per_hour),
    ]


def arena_pipeline(config: type[RunConfig]) -> Pipeline:
    """The pipeline of a leaderboard line that follows an arena's config in everything: the default pipeline and the
    inner validation of its runs, and the calibration and the decision rule its results are read with
    (:attr:`RunConfig.post_hoc`). The tags of a model's entry name what differs from it.
    """
    from tabarena.contexts.tabarena_v0pt2.run_config import Method
    from tabarena.pipeline import DEFAULT_PIPELINE

    stated = {name: getattr(config, name) for name in ("sampler", "features", "weighting")} | {"final": config.refit}
    stated |= Method(configs=1).resolved(config.validation).overrides() | config.pipeline()
    stated |= {place: element for place, element in config.post_hoc.items() if element is not None}
    return DEFAULT_PIPELINE.replace(**stated)


class Tuner:
    """The records of one method, read once, for the tuning views of the leaderboard.

    Args:
        source: The records of the method.
        specs: The task spec of every dataset the records are of, by name.
        planned: The configs the method runs on every split, counted from the default.
        ensemble_size: The greedy selection steps of an ensembled entry.
        seed_replicate: The seed replicate of the records; 0 on the leaderboard.
        kind: What the method is on a leaderboard, ``model`` or ``system`` (:attr:`MethodEntry.leaderboard_kind`).
        default: The pipeline of a method that states nothing, which the tags of an entry are held against;
            the one of a model when ``None``.
    """

    def __init__(
        self,
        source: RecordSource,
        specs: Mapping[str, TaskSpec],
        *,
        planned: int,
        ensemble_size: int = ENSEMBLE_SIZE,
        seed_replicate: int = 0,
        kind: str = "model",
        default: Pipeline | None = None,
    ):
        from tabarena.simulation.task_scored import TaskScoredEnsembleScorer

        self.method, self.specs, self.planned, self.kind = source.method, specs, planned, kind
        attempts = source.attempts(default)
        attempts = attempts[attempts.seed_replicate == seed_replicate]
        prices = [usd_per_hour(cpus, gpus) for cpus, gpus in zip(attempts.cpus, attempts.gpus, strict=True)]
        self.attempts = attempts.assign(usd_per_hour=np.asarray(prices, dtype="float64"))
        main = source.in_group(0)
        held = main.rows[main.rows.seed_replicate == seed_replicate]
        self._in_group = {split: set(rows.config) for split, rows in held.groupby(["dataset", "repeat", "fold"])}
        self._scorer, self._stored, self._mixed = None, set(), {}
        if planned > 1 and len(main.rows):
            sides = sides_of([main])
            if sides:
                options = {"ensemble_size": ensemble_size}
                self._scorer = TaskScoredEnsembleScorer(repository_of([main]), sides, ensembler_kwargs=options)
                self._stored = {(*split, name) for split, side in sides.items() for name in side.post}

    def _ensemble(self, dataset: str, position: int, names: list[str]) -> dict | None:
        """The ensemble of the configs with stored arrays among ``names``; ``None`` when there is none."""
        names = [name for name in names if (dataset, position, name) in self._stored]
        if self._scorer is None or not names:
            return None
        key = (dataset, position, tuple(names))
        if key not in self._mixed:
            result = self._scorer.evaluate_task(dataset, position, names)
            members = [name for name, used in zip(names, result["ensemble_models_used"], strict=True) if used]
            self._mixed[key] = {**result, "members": members}
        return self._mixed[key]

    def entries(self, *, k: int | None = None, budget_s: Mapping[str, float] | None = None) -> pd.DataFrame:
        """The entries of the method under one tuning view, one row per entry and outer split.

        Args:
            k: The view tries the first ``k`` configs.
            budget_s: The view tries configs in order within this time budget, per dataset in seconds.

        Returns:
            :data:`COLUMNS`. ``status`` is ``ok``, ``failed`` (no tried config finished) or ``missing`` (no
            record yet), and ``complete`` says whether every config of the entry has a record. The default
            entry is the same under every view, and a method with one planned config has no other entry.
            ``tags`` is one text (:func:`split_tags` gives the list).

        Raises:
            ValueError: Neither or both of ``k`` and ``budget_s`` are given.
        """
        if (k is None) == (budget_s is None):
            raise ValueError("a tuning view has a config count or a time budget, one of the two.")
        view, out = view_name(k), []
        for (dataset, repeat, fold), rows in self.attempts.groupby(SPLIT, sort=True):
            position = split_position(self.specs[dataset], int(repeat), int(fold))
            split = {"dataset": dataset, "fold": position, "repeat": int(repeat), "outer_fold": int(fold)}
            out.append(_default(self.method, split, rows))
            if self.planned > 1:
                limit = None if budget_s is None else float(budget_s[dataset])
                kept, missing = tried(rows, self.planned, k=k, budget_s=limit)
                group = self._in_group.get((dataset, int(repeat), int(fold)), set())
                out += _tuned(self.method, view, split, kept, len(missing), group, self._ensemble)
        return pd.DataFrame(out, columns=[name for name in COLUMNS if name != "kind"]).assign(kind=self.kind)[
            list(COLUMNS)
        ]


def tune(
    source: RecordSource,
    specs: Mapping[str, TaskSpec],
    *,
    planned: int,
    k: int | None = None,
    budget_s: Mapping[str, float] | None = None,
    **options: Any,
) -> pd.DataFrame:
    """The entries of one method under one tuning view: :meth:`Tuner.entries` of a :class:`Tuner` made for it."""
    return Tuner(source, specs, planned=planned, **options).entries(k=k, budget_s=budget_s)
