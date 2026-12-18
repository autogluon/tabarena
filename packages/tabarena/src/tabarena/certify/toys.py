"""The toy tasks certify runs a method on: small real Data Foundry tasks, and the changed copies its checks compare.

Every toy has numbers, a category column and missing values, three outer splits and a train side above the size
where the default inner folds repeat. A changed copy keeps the name's root seed, so a method draws the same seeds
on both and a difference in its predictions comes from the change alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path

    from data_foundry.task import Task

PROBLEMS = ("binary", "multiclass", "regression")
METRICS = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}
TARGET, WEIGHT, GROUP, TIME = "target", "weight", "group", "time"
SMILES, STEP = "molecule", "step"
UNIT, UNIT_WEIGHT = "cell", "cell_weight"
SPECTRUM_BINS = 24
"""The columns of the toy mass spectrum: more than the 21 points its smoothing needs."""
SEED = 20_261_205
"""The root seed of every toy task."""
ROWS = 1_500
FOLDS = 3


def toy_frame(problem: str, *, rows: int = ROWS, seed: int = 0, features: int = 0, classes: int = 3) -> pd.DataFrame:
    """The rows of a toy task: two numbers and a category that carry the signal, and one number that is noise.

    Args:
        problem: ``binary``, ``multiclass`` or ``regression``.
        rows: The number of rows.
        seed: The seed of the draw.
        features: More noise columns, for a task of a stated width.
        classes: The classes of a multiclass target.
    """
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=rows), rng.normal(size=rows)
    level = rng.integers(0, 4, size=rows)
    signal = a + 0.5 * b + np.array([-1.0, -0.3, 0.3, 1.0])[level] + rng.normal(scale=0.5, size=rows)
    b_seen = b.copy()
    b_seen[rng.random(rows) < 0.05] = np.nan
    frame = pd.DataFrame(
        {
            "num_a": a,
            "num_b": b_seen,
            "num_noise": rng.uniform(size=rows),
            "cat": pd.Categorical(np.array(["north", "east", "south", "west"])[level]),
        }
    )
    for k in range(features):
        frame[f"wide_{k}"] = rng.normal(size=rows).astype(np.float32)
    frame[TARGET] = _target(signal, problem, classes)
    return frame


def _target(signal: np.ndarray, problem: str, classes: int = 3) -> np.ndarray:
    if problem == "regression":
        return signal
    if problem == "binary":
        return np.where(signal > 0, "yes", "no")
    edges = np.quantile(signal, np.linspace(0, 1, classes + 1)[1:-1])
    return np.array([f"class_{k:03d}" for k in range(classes)])[np.searchsorted(edges, signal)]


def toy_splits(rows: int, folds: int = FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    """``folds`` outer splits: a row is a test row of the split its position names."""
    at = np.arange(rows)
    return [(at[at % folds != k], at[at % folds == k]) for k in range(folds)]


def build(frame: pd.DataFrame, folder: Path, *, name: str, problem: str, splits: Any = None, **roles: Any) -> Task:
    """The toy task of a frame, written below ``folder``."""
    from data_foundry.task import Task

    return Task.from_frame(
        frame,
        target=TARGET,
        metric=roles.pop("metric", METRICS[problem]),
        splits=toy_splits(len(frame)) if splits is None else splits,
        name=name,
        path=folder / name,
        problem_type=problem,
        seed=SEED,
        **roles,
    )


def shuffled_test_labels(frame: pd.DataFrame, test: np.ndarray, *, seed: int = 1) -> pd.DataFrame:
    """The same rows with the labels of the test rows moved among them."""
    out = frame.copy()
    out.loc[out.index[test], TARGET] = out[TARGET].to_numpy()[np.random.default_rng(seed).permutation(test)]
    return out


@dataclass(frozen=True)
class Relabelled:
    """A frame in which some train rows carry labels that are independent of everything else."""

    frame: pd.DataFrame
    rows: np.ndarray
    """The row positions that were relabelled."""
    labels: np.ndarray
    """Their new labels."""


def random_train_labels(
    frame: pd.DataFrame, train: np.ndarray, problem: str, *, share: float = 0.3, seed: int = 2
) -> Relabelled:
    """Replace the labels of a share of the train rows: a class drawn evenly, or the labels of these rows permuted.

    A prediction made without the label of such a row agrees with it by chance alone, whatever the model.
    """
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(train, size=int(share * len(train)), replace=False))
    target = frame[TARGET].to_numpy()
    if problem == "regression":
        labels = target[rng.permutation(rows)]
    else:
        labels = rng.choice(np.unique(target), size=len(rows))
    out = frame.copy()
    out.loc[out.index[rows], TARGET] = labels
    return Relabelled(out, rows, labels)


def weighted_frame(problem: str, *, favour: int, rows: int = ROWS, seed: int = 3) -> pd.DataFrame:
    """Two mixed populations with opposite signals and no feature that tells them apart; the weight favours one.

    A fit that follows the weights learns the signal of the favoured population, so its predictions turn around
    with ``favour``. A fit that ignores them sees both signals cancel.
    """
    rng = np.random.default_rng(seed)
    a = rng.normal(size=rows)
    population = rng.integers(0, 2, size=rows)
    signal = np.where(population == 0, a, -a) + rng.normal(scale=0.3, size=rows)
    frame = pd.DataFrame({"num_a": a, "num_noise": rng.uniform(size=rows)})
    frame[TARGET] = _target(signal, problem)
    frame[WEIGHT] = np.where(population == favour, 1.0, 0.02)
    return frame


@dataclass(frozen=True)
class Renamed:
    """A frame with other feature names, another column order and another row order."""

    frame: pd.DataFrame
    splits: list[tuple[np.ndarray, np.ndarray]]
    source: np.ndarray
    """Per row of the frame, its row position in the frame it came from."""


def renamed(frame: pd.DataFrame, *, columns: bool = True, seed: int = 4) -> Renamed:
    """The same task with its rows in another order and, with ``columns``, under other column names in another
    column order. The row order depends on the seed alone, so two calls give frames whose rows line up.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame))
    features = [c for c in frame.columns if c != TARGET]
    names = {c: f"col_{k}" for k, c in enumerate(rng.permutation(features))}
    out = frame.rename(columns=names)[[*sorted(names.values(), reverse=True), TARGET]] if columns else frame
    out = out.iloc[order]
    position = np.empty(len(frame), dtype=np.int64)
    position[order] = np.arange(len(frame))
    splits = [(np.sort(position[train]), np.sort(position[test])) for train, test in toy_splits(len(frame))]
    return Renamed(out.reset_index(drop=True), splits, order)


def case_frames(seed: int = 5) -> dict[str, tuple[pd.DataFrame, str, dict[str, Any]]]:
    """Frames for the element suites, by name: the frame, its problem type and the options of its task.

    They cover what a default element reads: a row budget, rare classes, groups with one label each, a time with
    a gap, a time that dates the label (no row gets it at prediction), a time with units that the score counts once, training weights, text and a datetime column, a SMILES column, a raw mass spectrum, and groups whose
    rows a model may read when it predicts a row (all of them, or the ones up to the row's time).
    """
    from data_foundry.schema import RowBudget, SpecialFeature, SpectrumDetails

    rng = np.random.default_rng(seed)
    rare = toy_frame("multiclass", rows=1_800, seed=seed)
    rare.loc[rare.index[:1], TARGET] = "rare_one"
    grouped = toy_frame("binary", rows=1_800, seed=seed + 1)
    grouped[GROUP] = rng.integers(0, 90, size=len(grouped))
    grouped[TARGET] = grouped.groupby(GROUP)[TARGET].transform("first")
    temporal = toy_frame("regression", rows=1_800, seed=seed + 2)
    temporal[TIME] = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.permutation(len(temporal)) // 3, unit="h")
    weighted = toy_frame("binary", rows=3_000, seed=seed + 3)
    weighted[WEIGHT] = rng.uniform(0.1, 3.0, size=len(weighted))
    mixed = toy_frame("binary", rows=900, seed=seed + 4)
    words = np.array(["pump", "valve", "leak", "noise", "hot", "cold", "replace", "check"])
    mixed["text"] = pd.Series([" ".join(rng.choice(words, size=4)) for _ in range(len(mixed))], dtype="string")
    mixed["when"] = pd.Timestamp("2023-06-01") + pd.to_timedelta(rng.integers(0, 10_000, size=len(mixed)), unit="h")
    temporal_splits = _forward_splits(temporal[TIME])
    cells = temporal.copy()
    along_time = np.argsort(np.argsort(cells[TIME].to_numpy(), kind="stable"), kind="stable")
    cells[UNIT] = along_time // 40  # 40 rows in a row along the time: the cuts of inner folds pass through some
    cells[UNIT_WEIGHT] = 1.0 / cells.groupby(UNIT)[UNIT].transform("size")
    molecules = toy_frame("regression", rows=900, seed=seed + 7)
    formulas = np.array(["CCO", "CCN", "CCC", "c1ccccc1", "CC(=O)O", "CCCCO", "C1CCCCC1", "CC(C)O"])
    molecules[SMILES] = pd.Series(rng.choice(formulas, size=len(molecules)), dtype="string")
    molecule = SpecialFeature(
        name=SMILES,
        kind="smiles",
        layout="column",
        columns=[SMILES],
        description="A molecule as a SMILES string.",
        encoding_required=True,
    )
    spectra = toy_frame("multiclass", rows=900, seed=seed + 8)
    bins = [f"mz_{k:02d}" for k in range(SPECTRUM_BINS)]
    spectra[bins] = rng.gamma(2.0, 50.0, size=(len(spectra), SPECTRUM_BINS))
    spectrum = SpecialFeature(
        name="spectrum",
        kind="spectrum",
        layout="group",
        columns=bins,
        description="A raw mass spectrum.",
        encoding_required=False,
        details=SpectrumDetails(
            axis=np.linspace(1_000.0, 4_000.0, SPECTRUM_BINS).tolist(),
            axis_unit="m/z",
            technique="mass_spectrometry",
            state="raw",
        ),
    )
    context = toy_frame("binary", rows=1_800, seed=seed + 9)
    context[GROUP] = rng.integers(0, 90, size=len(context))
    past = toy_frame("regression", rows=1_800, seed=seed + 10)
    past[GROUP] = rng.integers(0, 90, size=len(past))
    past[STEP] = rng.permutation(len(past)) // 4
    return {
        "budget": (
            toy_frame("multiclass", rows=3_000, seed=seed + 5),
            "multiclass",
            {"row_budget": RowBudget(train=600, test=1_000)},
        ),
        "rare": (rare, "multiclass", {}),
        "regression": (toy_frame("regression", rows=1_200, seed=seed + 6), "regression", {}),
        "grouped": (grouped, "binary", {"group": GROUP, "group_labels": "per_group"}),
        "temporal": (temporal, "regression", {"time": TIME, "gap": 5, "gap_unit": "hours", "splits": temporal_splits}),
        "label_time": (
            temporal,
            "regression",
            {"time": TIME, "time_of": "label", "gap": 5, "gap_unit": "hours", "splits": temporal_splits},
        ),
        "temporal_units": (
            cells,
            "regression",
            {"time": TIME, "unit": UNIT, "validation_weight": UNIT_WEIGHT, "splits": temporal_splits},
        ),
        "weighted": (weighted, "binary", {"sample_weight": WEIGHT}),
        "mixed": (mixed, "binary", {}),
        "smiles": (molecules, "regression", {"special_features": [molecule]}),
        "spectrum": (spectra, "multiclass", {"special_features": [spectrum]}),
        "group_context": (
            context,
            "binary",
            {"group": GROUP, "group_context": "all_rows", "splits": _group_splits(context[GROUP])},
        ),
        "past_context": (
            past,
            "regression",
            {"group": GROUP, "group_time": STEP, "group_context": "past_rows", "splits": _group_splits(past[GROUP])},
        ),
    }


GROUP_CONTEXTS = ("none", "all_rows", "past_rows")
GROUP_CASES = (("none", 1), ("all_rows", 1), ("past_rows", 1), ("all_rows", 2))
"""The grouped toys of certify: a grouping context and the number of group columns."""


def grouped_case(
    problem: str, context: str, *, columns: int = 1, rows: int = ROWS, size: int = 20, seed: int = 12
) -> tuple[pd.DataFrame, dict]:
    """A toy task whose groups carry signal, for a grouping context: the frame and the options of its task.

    Each group has a level that moves the target. The column ``num_group`` holds the level plus noise, so the
    mean over a group's rows tells the level better than one row does: a model that reads other rows has a
    reason to, and the groups it may not read change its predictions when it does. Outer splits keep a group
    on one side. Under ``past_rows`` the column ``step`` orders the rows of a group, two rows at each step (rows
    at one step see each other). With ``columns=2`` a group is named by two columns, neither of which is a group
    alone.
    """
    frame = toy_frame(problem, rows=rows, seed=seed)
    rng = np.random.default_rng(seed + 1)
    group = rng.permutation(rows) // size
    level = rng.normal(size=rows // size + 1)[group]
    frame["num_group"] = level + rng.normal(size=rows)
    signal = frame["num_a"].to_numpy() + 1.5 * level + rng.normal(scale=0.3, size=rows)
    frame[TARGET] = _target(signal, problem)
    splits = _group_splits(pd.Series(group))
    if columns == 2:
        frame["group_a"], frame["group_b"] = group // 10, group % 10
        on: Any = ["group_a", "group_b"]
    else:
        frame[GROUP], on = group, GROUP
    roles: dict[str, Any] = {"group": on, "group_context": context, "splits": splits}
    if context == "past_rows":
        frame[STEP] = pd.Series(np.arange(rows)).groupby(group).cumcount().to_numpy() // 2
        roles["group_time"] = STEP
    return frame, roles


def _group_splits(group: pd.Series, folds: int = FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    """``folds`` outer splits that keep a group on one side: a group is a test group of the split its number names."""
    at, of = np.arange(len(group)), group.to_numpy() % folds
    return [(at[of != k], at[of == k]) for k in range(folds)]


def _forward_splits(time: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """One split in time: the last fifth of the rows is the test side, behind a gap of five hours."""
    order = np.argsort(time.to_numpy(), kind="stable")
    cut = time.to_numpy()[order[int(0.8 * len(order))]]
    at = np.arange(len(time))
    train = at[time.to_numpy() < cut - np.timedelta64(5, "h")]
    return [(train, at[time.to_numpy() >= cut])]
