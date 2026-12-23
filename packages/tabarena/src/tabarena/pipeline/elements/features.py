"""Feature steps: model-agnostic feature computations that run before a method is fitted.

A step names the columns it consumes and returns the columns that replace them. Its scope says on which
rows it may be fitted: nothing (``value``, ``row``), the outer-train rows without labels (``split``), or
the fit side of each inner fold (``fold``). TabArena applies value, row and split steps before a fit, for
models and systems alike; fold steps run inside the method.

A split step can read more of a row than its columns: the output of a :class:`RowEncoder`, a computation of the
row alone that costs too much to run in every fit (a language model that reads the row). TabArena hands the step
that output as :class:`Cells`, read from the entry of the dataset where the feature cache holds one.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import pandas as pd

from tabarena.pipeline.element import element, ref_of
from tabarena.utils.training_data import UNSTATED, TrainingData

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from data_foundry.task import TaskInfo, TestData, TrainData

    from tabarena.method.weights import HubWeights
    from tabarena.pipeline.feature_cache import FeatureCache

Scope = Literal["value", "row", "split", "fold"]

UNIT_KEY = "__unit__"
"""Extra column a step with ``reads_unit_rows`` receives: the key of each row's unit (its group)."""
TIME_KEY = "__time__"
"""Extra column a step with ``reads_unit_rows`` receives: the order of the rows inside a unit, or all missing."""
GROUP_KEY = "__group_key__"
"""The column :class:`GroupKey` writes: the group of each row, for a method that reads group keys."""


CELL_CHUNK = 16_384
"""The rows of one chunk of :meth:`Cells.chunks`: 0.5 GB of a 4,096-wide column in double precision."""


class RowEncoder:
    """A computation of one row that a split step reads next to its columns, such as a language model's reading.

    A subclass is a frozen dataclass and a registered element. Its output for a row depends on that row alone:
    no other row, no label and no split. One entry per dataset therefore holds it for every split and every
    method (:meth:`~tabarena.pipeline.feature_cache.FeatureCache.cells`), and the step that reads it fits what is
    left (a reduction, a scaling) on the train rows of a split.
    """

    def reads(self, info: TaskInfo) -> list[str]:
        """The feature columns of a row the encoder reads, in the order it reads them."""
        raise NotImplementedError

    def encode(self, X: pd.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
        """Per column of ``columns`` an array with one row per row of ``X``, in half precision.

        Args:
            X: The columns the encoder reads, as the task ships them.
            columns: The columns of ``X`` that get an output.
        """
        raise NotImplementedError

    def weights(self) -> tuple[HubWeights, ...]:
        """The Hub commits the encoder reads. A build of its cells fetches them into the run mirror and reads them
        from there with the Hub offline, as an item reads the weights of its method.
        """
        return ()

    def training_data(self) -> TrainingData:
        """What the weights of the encoder were trained on; yes, on real data, for one that does not state it."""
        return UNSTATED


@dataclass(frozen=True)
class Cells:
    """The output of a :class:`RowEncoder` for the rows of a frame: per column, one array row per frame row."""

    arrays: Mapping[str, np.ndarray]
    rows: np.ndarray | None = None
    """The position of each frame row in the arrays, for arrays of a whole dataset; ``None`` for arrays of the rows."""
    seconds_per_row: float = 0.0
    """What the entry the arrays were read from says the encoder costs per row; 0 for arrays computed here."""

    def __len__(self) -> int:
        return len(next(iter(self.arrays.values()))) if self.rows is None else len(self.rows)

    def __getitem__(self, column: str) -> np.ndarray:
        block = self.arrays[column]
        return np.asarray(block if self.rows is None else block[self.rows])

    def chunks(self, column: str, size: int = CELL_CHUNK) -> Iterator[np.ndarray]:
        """The rows of a column in order, ``size`` at a time, so that a wide column never is in memory twice."""
        block = self.arrays[column]
        for start in range(0, len(self), size):
            part = slice(start, start + size)
            yield np.asarray(block[part] if self.rows is None else block[self.rows[part]])


class FeatureStep:
    """One feature computation. A subclass is a frozen dataclass and a registered element.

    The dataclass fields are the parameters. What :meth:`fit` returns is the state, which :meth:`transform`
    receives again; the object itself never changes.
    """

    scope: ClassVar[Scope]
    reads_unit_rows: ClassVar[bool] = False
    """Whether the step transforms a row from the other rows of its unit; it then receives two extra
    columns, :data:`UNIT_KEY` and :data:`TIME_KEY`, and its output may not depend on other units."""
    state_growth: ClassVar[Literal["none", "vocabulary", "rows"]] = "none"
    cached: ClassVar[bool] = False
    """Whether computing the step costs more than reading it, so that its output is worth a cache entry."""
    computed_on: ClassVar[Literal["cpu", "gpu"]] = "cpu"
    """The kind of machine that computes the cache entries of the step, whose price its stored seconds have."""
    acts_on: ClassVar[str | None] = None
    """The dataset subset outside which the step changes nothing, as a key of the arena's subset catalog; ``None``
    for a step that can change any task (:func:`tabarena.pipeline.element.acts_on`)."""

    def training_data(self) -> TrainingData | None:
        """What the pretrained weights the step reads with were trained on; ``None`` for a step without any.

        A step with an :meth:`encoder` that does not state it counts as trained on real data.
        """
        return None if self.encoder() is None else self.encoder().training_data()

    def consumes(self, info: TaskInfo) -> list[str]:
        """The feature columns the step reads and replaces."""
        raise NotImplementedError

    def adds(self, info: TaskInfo) -> list[str]:
        """The columns the step writes on a task without reading a feature column: none, for most steps.

        A step that names some runs on a task where it consumes nothing, and its output joins the columns at
        their end.
        """
        return []

    def width(self, info: TaskInfo) -> int:
        """The most columns that replace the consumed ones on a task, read from what the task declares."""
        return len(self.consumes(info)) + len(self.adds(info))

    def encoder(self) -> RowEncoder | None:
        """The row encoder whose output the step reads next to its columns; ``None`` for a step without one.

        A split step with an encoder takes ``cells`` in :meth:`fit` and :meth:`transform`: the encoder's output
        for the rows of ``X`` (:class:`Cells`).
        """
        return None

    def fit(self, X: pd.DataFrame, info: TaskInfo, y: pd.Series | None = None) -> object:
        """Fit on the consumed columns of the rows the scope allows; ``y`` only reaches a fold step."""
        return None

    def transform(self, X: pd.DataFrame, state: object = None) -> pd.DataFrame:
        """The columns that replace the consumed ones, on the index of ``X``."""
        raise NotImplementedError


def cells_of(
    step: FeatureStep, frame: pd.DataFrame, raw: pd.DataFrame, info: TaskInfo, cache: FeatureCache | None = None
) -> dict[str, Cells]:
    """The ``cells`` argument of a step for the rows of ``frame``; empty for a step without a row encoder.

    The cells are read from the entry of the dataset where ``cache`` holds one for every column: the rows of
    ``frame`` are then looked up by their position in the dataset, as an entry by row is. Otherwise the encoder
    runs here on the rows of ``raw`` (the columns as the task ships them), with the step's own columns as
    ``frame`` holds them.
    """
    encoder = step.encoder()
    if encoder is None:
        return {}
    columns = [c for c in frame.columns if c not in (UNIT_KEY, TIME_KEY)]
    stored = cache.cells(encoder, columns) if cache is not None else None
    if stored is not None:
        arrays, seconds = stored
        rows = np.asarray(frame.index, dtype="int64")
        if len(rows) and (rows.min() < 0 or rows.max() >= len(next(iter(arrays.values())))):
            raise LookupError(f"The cells of {type(encoder).__name__} do not hold every row asked for.")
        return {"cells": Cells(arrays, rows, seconds)}
    read = [c for c in encoder.reads(info) if c in raw.columns or c in columns]
    rows = raw.loc[frame.index, [c for c in read if c in raw.columns]].assign(**{c: frame[c] for c in columns})
    return {"cells": Cells(encoder.encode(rows[read], columns))}


@dataclass
class _FittedStep:
    name: str
    step: FeatureStep
    columns: list[str]
    state: object = None
    hit: Any = None  # a feature_cache.Hit when the output is read from the cache
    cache: Any = None  # the feature cache a step with a row encoder reads its cells from
    fit_cells: Any = None  # the index and the cells of the fit rows, until those rows are transformed


@element("feature_steps", version=1)
@dataclass(frozen=True)
class FeatureSteps:
    """Named feature steps, applied in order. A step sees the columns as the steps before it left them."""

    steps: tuple[tuple[str, FeatureStep], ...] = ()

    def __post_init__(self) -> None:
        names = [name for name, _ in self.steps]
        if len(set(names)) != len(names):
            raise ValueError(f"Feature step names have to differ, got {names}.")

    def __getitem__(self, name: str) -> FeatureStep:
        return dict(self.steps)[name]

    def __hash__(self) -> int:
        return hash(repr(self.steps))

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.steps]

    def swap(self, name: str, step: FeatureStep) -> FeatureSteps:
        """The same steps with another step under ``name``."""
        self[name]  # an unknown name is an error
        return FeatureSteps(tuple((n, step if n == name else s) for n, s in self.steps))

    def without(self, name: str) -> FeatureSteps:
        """The same steps without ``name``."""
        self[name]
        return FeatureSteps(tuple((n, s) for n, s in self.steps if n != name))

    def plus(self, name: str, step: FeatureStep) -> FeatureSteps:
        """The same steps and one more under ``name``, after them."""
        return FeatureSteps((*self.steps, (name, step)))

    def fold_steps(self) -> tuple[FeatureStep, ...]:
        """The steps a method fits on the fit side of each inner fold."""
        return tuple(step for _, step in self.steps if step.scope == "fold")

    def width(self, info: TaskInfo) -> int:
        """The most feature columns the value, row and split steps hand a model on a task.

        It is read from what the task declares, so it is known before a step runs: each step replaces the
        columns it reads by at most its :meth:`FeatureStep.width`. A step that drops a column it finds constant,
        or keeps fewer parts of a date, hands on fewer, so the number is a bound. It is what the size of a task
        counts in a budget (``BudgetPolicy.features``): a text column is 32 columns to a model and a SMILES
        more than a thousand.
        """
        steps = [step for _, step in self.steps if step.scope != "fold"]
        return len(info.features) + sum(step.width(info) - len(step.consumes(info)) for step in steps)

    def first_reads(self, info: TaskInfo) -> dict[str, tuple[list[str], list[str]]]:
        """Per value, row and split step with columns on a task: its columns, and those no earlier step reads.

        Both are read from what the task declares, so they are known before a step runs. A step replaces the
        columns it reads: what a later step finds of them shows only when the steps run.
        """
        reads, taken = {}, set()
        for name, step in self.steps:
            columns = step.consumes(info) if step.scope != "fold" else []
            if columns:
                reads[name] = (columns, [c for c in columns if c not in taken])
            taken |= set(columns)
        return reads

    def dataset_cached(self, info: TaskInfo) -> set[str]:
        """The cached value and row steps that are the first to read every one of their columns on a task.

        Only these have a cache entry of the dataset, since such an entry is computed from the columns as the
        task ships them. The run, the builder of the entries and the check of a launch all decide by this, so a
        step behind another one on a column of its own is computed where it stands and has no entry to lack.
        """
        return {
            name
            for name, (columns, fresh) in self.first_reads(info).items()
            if self[name].cached and self[name].scope in ("value", "row") and len(fresh) == len(columns)
        }

    def fit(self, train: TrainData, *, cache: FeatureCache | None = None) -> FittedSteps:
        """Fit every value, row and split step on the train rows, in order."""
        return self.fit_transform(train, cache=cache)[0]

    def fit_transform(self, train: TrainData, *, cache: FeatureCache | None = None) -> tuple[FittedSteps, TrainData]:
        """As :meth:`fit`, and the transformed train rows that the fit computed on its way."""
        X, info = train.X, train.info
        fitted = FittedSteps(n_features_in=X.shape[1])
        rows = rows_hash(X.index)
        made_by: dict[str, str] = {}  # column name to the step that wrote it
        by_dataset = self.dataset_cached(info) if cache is not None else set()
        for name, step in self.steps:
            if step.scope == "fold":
                continue
            columns = [c for c in step.consumes(info) if c in X.columns]
            if not columns and not step.adds(info):
                continue
            upstream = sorted({made_by[c] for c in columns if c in made_by})
            start = time.perf_counter()
            hit = None
            if cache is not None and step.cached and (step.scope == "split" or name in by_dataset):
                hit = cache.lookup(step, columns, upstream=[ref_of(self[u]) for u in upstream], rows_hash=rows)
            if hit is None:
                one = _fit_one(name, step, columns, X, train, cache)
            else:
                one = _FittedStep(name, step, columns, hit=hit)
                fitted.cached_seconds[name] = hit.seconds_for(X[columns])
                fitted.cache_entries[name] = hit.sha256
            before = set(X.columns)
            X = _apply(one, X, train)
            fitted.seconds[name] = time.perf_counter() - start
            fitted.cache_use[name] = "off" if cache is None or not step.cached else "miss" if hit is None else "hit"
            made_by.update(dict.fromkeys(set(X.columns) - before | set(columns) & set(X.columns), name))
            fitted.steps.append(one)
        fitted.n_features_out = X.shape[1]
        return fitted, dataclasses.replace(train, X=X)


@dataclass
class FittedSteps:
    """Feature steps as fitted on one train side."""

    steps: list[_FittedStep] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    """Per step: fit and transform of the train rows, as measured in this run. For a step read from the
    cache: the seconds it took to read the entry and to place it on the rows."""
    test_seconds: dict[str, float] = field(default_factory=dict)
    """Per step: transform of the rows given after the fit, as measured in this run."""
    cached_seconds: dict[str, dict] = field(default_factory=dict)
    """Per step read from the cache: its stored seconds for the fit (``fit``), the train rows (``train``)
    and the rows given after the fit (``test``, ``None`` until such rows are given)."""
    cache_entries: dict[str, str] = field(default_factory=dict)
    """Per step read from the cache: the sha256 of the entry."""
    cache_use: dict[str, str] = field(default_factory=dict)
    """Per step: ``hit``, ``miss`` or ``off``."""
    n_features_in: int = 0
    n_features_out: int = 0

    def transform(self, data: TrainData | TestData) -> TrainData | TestData:
        """Apply the fitted steps to other rows of the same task."""
        X = data.X
        for one in self.steps:
            start = time.perf_counter()
            if one.hit is not None:
                self.cached_seconds[one.name]["test"] = one.hit.test_seconds(X[one.columns])
            X = _apply(one, X, data)
            self.test_seconds[one.name] = self.test_seconds.get(one.name, 0.0) + time.perf_counter() - start
        return dataclasses.replace(data, X=X)

    def read_seconds(self, rows: Literal["train", "test"]) -> float:
        """The measured seconds of the steps whose output came from the cache, on the train or the later rows.

        They are what reading cost in this run. A method is charged the stored seconds of those steps instead.
        """
        measured = self.seconds if rows == "train" else self.test_seconds
        return float(sum(measured.get(name, 0.0) for name in self.cached_seconds))


def rows_hash(index: pd.Index) -> str:
    """A hash of row positions in their order: 16 hex characters of sha256 over their int64 values."""
    return hashlib.sha256(np.asarray(index, dtype="<i8").tobytes()).hexdigest()[:16]


def _view(step: FeatureStep, frame: pd.DataFrame, data: Any) -> pd.DataFrame:
    """The frame a step receives: its consumed columns, with the unit key and order for a step that reads unit rows."""
    if not step.reads_unit_rows:
        return frame
    unit = data.groups if data.groups is not None else data.units
    order = getattr(data, "group_time", None)
    order = order if order is not None else data.time
    return frame.assign(
        **{
            UNIT_KEY: np.arange(len(frame)) if unit is None else unit.to_numpy(),
            TIME_KEY: np.full(len(frame), np.nan) if order is None else order.to_numpy(),
        }
    )


def _fit_one(
    name: str, step: FeatureStep, columns: list[str], X: pd.DataFrame, train: Any, cache: FeatureCache | None
) -> _FittedStep:
    """One step fitted on its columns of the train rows; the cells of a row encoder are kept for their transform."""
    view = _view(step, X[columns], train)
    cells = cells_of(step, view, train.X, train.info, cache)
    one = _FittedStep(name, step, columns, state=step.fit(view, train.info, **cells))
    if cells:
        one.cache, one.fit_cells = cache, (view.index, cells)
    return one


def _apply(one: _FittedStep, X: pd.DataFrame, data: Any) -> pd.DataFrame:
    """``X`` with the consumed columns of one fitted step replaced by its output, at the place of the first one."""
    view = _view(one.step, X[one.columns], data)
    if one.hit is not None:
        out = one.hit.output(one.step, view)
    else:
        kept, one.fit_cells = one.fit_cells, None  # the fit rows are transformed once, right after the fit
        same = kept is not None and kept[0].equals(view.index)
        cells = kept[1] if same else cells_of(one.step, view, data.X, data.info, one.cache)
        out = one.step.transform(view, one.state, **cells)
    out = out.drop(columns=[UNIT_KEY, TIME_KEY], errors="ignore")
    if not out.index.equals(X.index):
        raise ValueError(f"Feature step {one.name!r} returned other rows than it was given.")
    rest = X.drop(columns=one.columns)
    clash = sorted(set(out.columns) & set(rest.columns))
    if clash or not out.columns.is_unique:
        raise ValueError(f"Feature step {one.name!r} writes columns that exist already: {clash[:5]}.")
    at = min((X.columns.get_loc(c) for c in one.columns), default=X.shape[1])
    return pd.concat([rest.iloc[:, :at], out, rest.iloc[:, at:]], axis=1)


# --- the default steps --------------------------------------------------------------------------------------


@element("types", version=1)
@dataclass(frozen=True)
class Types(FeatureStep):
    """Two-valued columns become 0/1; constant columns and copies of an earlier column are dropped.

    A missing value counts as a value, as in AutoGluon's type step. A column of dtype ``category`` keeps its
    dtype and levels unless ``categories`` is set. The other numeric columns reach the model in a NumPy dtype
    (:func:`numpy_numeric`): a pandas nullable integer, float or boolean column and an unsigned integer one
    break models that read the frame as it is (``pandas.NA`` in scikit-learn, ``uint32`` in torch).
    """

    categories: bool = False
    """Also turn a category column with two values into 0/1, as BeyondArena does."""
    scope: ClassVar[Scope] = "split"

    def consumes(self, info: TaskInfo) -> list[str]:
        return info.columns("numeric") + info.columns("categorical")

    def fit(self, X: pd.DataFrame, info: TaskInfo, y: pd.Series | None = None) -> dict:
        booleans, keep, seen = {}, [], set()
        for col in X:
            values = X[col].unique()
            if len(values) <= 1:
                continue
            if len(values) == 2 and (self.categories or not isinstance(X[col].dtype, pd.CategoricalDtype)):
                booleans[col] = _true_value(values)
            encoded = _as_boolean(X[col], booleans[col]) if col in booleans else X[col]
            key = _column_key(encoded)
            if key not in seen:
                seen.add(key)
                keep.append(col)
        return {"keep": keep, "booleans": {c: v for c, v in booleans.items() if c in keep}}

    def transform(self, X: pd.DataFrame, state: dict) -> pd.DataFrame:
        out = X[state["keep"]]
        recast = {c: numpy_numeric(out[c]) for c in out if c not in state["booleans"] and _recast(out[c].dtype)}
        if state["booleans"]:
            recast.update({c: _as_boolean(X[c], v) for c, v in state["booleans"].items()})
        return out.assign(**recast) if recast else out


def _recast(dtype: Any) -> bool:
    """Whether a column of this dtype is numeric in a dtype that :func:`numpy_numeric` changes."""
    if isinstance(dtype, pd.CategoricalDtype) or not (
        pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
    ):
        return False
    return isinstance(dtype, pd.api.extensions.ExtensionDtype) or dtype.kind == "u"


def numpy_numeric(column: pd.Series) -> pd.Series:
    """A numeric column in a NumPy dtype with the same values.

    A column with a missing value becomes ``float64`` with NaN; one without keeps its kind: a signed integer
    becomes ``int64``, an unsigned one ``int64`` unless a value is out of its range (then ``float64``), a float
    one ``float64`` and a boolean one ``bool``.
    """
    dtype = column.dtype
    if column.isna().any():
        values = column.to_numpy(dtype="float64", na_value=np.nan)
    elif pd.api.types.is_bool_dtype(dtype):
        values = column.to_numpy(dtype="bool")
    elif pd.api.types.is_integer_dtype(dtype):
        fits = dtype.kind != "u" or len(column) == 0 or int(column.max()) <= np.iinfo(np.int64).max
        values = column.to_numpy(dtype="int64" if fits else "float64")
    else:
        values = column.to_numpy(dtype="float64")
    return pd.Series(values, index=column.index, name=column.name)


def _true_value(values: Any) -> Any:
    """Of two distinct values the one that becomes 1: the one that is not missing, else the larger."""
    present = [v for v in values if not pd.isna(v)]
    if len(present) == 1:
        return present[0]
    try:
        return max(present)
    except TypeError:
        return max(present, key=str)


def _as_boolean(column: pd.Series, true_value: Any) -> pd.Series:
    """1 where the column holds ``true_value``, 0 for every other value, a missing or an unseen one included."""
    return pd.Series(column.eq(true_value).fillna(False).to_numpy(dtype="int8"), index=column.index, name=column.name)


def _column_key(column: pd.Series) -> tuple:
    """Equal for two columns that are copies: equal values of one dtype kind, or categories that map one to one."""
    if (
        isinstance(column.dtype, pd.CategoricalDtype)
        or column.dtype.kind in "OUS"
        or pd.api.types.is_string_dtype(column)
    ):
        return ("codes", pd.factorize(column)[0].tobytes())
    values = column.to_numpy(dtype="float64", na_value=np.nan) if column.dtype.kind not in "iub" else column.to_numpy()
    return (values.dtype.kind, values.tobytes())


CONTROL_CHARACTERS = r"[\x00-\x08\x0e-\x1f\x7f]"
"""Non-printable ASCII control characters, without tab, line feed and carriage return."""


def clean_text(text: pd.Series) -> pd.Series:
    """BeyondArena's text cleaning: missing as ``NA``, NFKC form, no control characters, single spaces, lower case."""
    return (
        text.astype(object)
        .where(text.notna(), "NA")
        .astype(str)
        .str.normalize("NFKC")
        .str.replace(CONTROL_CHARACTERS, "", regex=True)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.lower()
    )


def block_scale(block: np.ndarray) -> float:
    """The total standard deviation of a block of columns; 1 for a block that does not vary."""
    scale = np.sqrt(np.nansum(np.nanvar(block, ddof=0, axis=0)))
    return 1.0 if scale < 10 * np.finfo(scale.dtype).eps else float(scale)


NULL_SINGULAR = 1e-10
"""A component of the text SVD whose singular value is at most this share of the largest holds rounding noise."""


def _null(svd: Any) -> np.ndarray:
    """Which components of a fitted SVD have no singular value to speak of."""
    return svd.singular_values_ <= NULL_SINGULAR * svd.singular_values_.max()


@element("text_tfidf", version=1)
@dataclass(frozen=True)
class TfidfText(FeatureStep):
    """TF-IDF on character n-grams inside word boundaries, then SVD. One vocabulary and one SVD per text column.

    With few rows or few terms there is no SVD and the first TF-IDF columns are kept. The block of a column is
    divided by its total standard deviation on the train rows. Output columns are named ``<column>.<NN>``.

    The SVD is computed in double precision and the columns are stored in single precision. In single precision
    the rounding of a machine decides the components wherever two singular values lie close together, and two
    machines then give columns that differ in their leading digits. A column with fewer patterns than components
    has components without a singular value, which hold rounding noise that a method would scale up to a
    feature: they are set to zero (:data:`NULL_SINGULAR`). Components of equal singular values (strings that
    occur equally often and share no n-gram) are one basis of their space among many in any precision: a run
    whose methods have to read the same columns reads the step from the feature cache
    (``TABARENA_FEATURE_CACHE_MODE=require``).
    """

    n_components: int = 32
    ngram_range: tuple[int, int] = (3, 4)
    scope: ClassVar[Scope] = "split"
    state_growth: ClassVar = "vocabulary"
    cached: ClassVar[bool] = True
    acts_on: ClassVar[str | None] = "modality-text"

    def consumes(self, info: TaskInfo) -> list[str]:
        return info.columns("text")

    def width(self, info: TaskInfo) -> int:
        return self.n_components * len(self.consumes(info))

    def fit(self, X: pd.DataFrame, info: TaskInfo, y: pd.Series | None = None) -> dict:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        state = {}
        for col in X:
            tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(self.ngram_range))
            try:
                terms = tfidf.fit_transform(clean_text(X[col]))  # float64
            except ValueError:  # no term at all: the column gives no feature
                state[col] = None
                continue
            svd = None
            if min(terms.shape) > self.n_components:
                svd = TruncatedSVD(n_components=self.n_components, random_state=0)
                block = svd.fit_transform(terms)
                block[:, _null(svd)] = 0.0
            else:
                block = terms[:, : self.n_components].toarray()
            state[col] = (tfidf, svd, block_scale(block))
        return state

    def transform(self, X: pd.DataFrame, state: dict) -> pd.DataFrame:
        blocks = []
        for col in X:
            if state[col] is None:
                continue
            tfidf, svd, scale = state[col]
            terms = tfidf.transform(clean_text(X[col]))
            block = terms[:, : self.n_components].toarray()
            if svd is not None:
                block = svd.transform(terms)
                block[:, _null(svd)] = 0.0
            digits = len(str(block.shape[1] - 1))
            names = [f"{col}.{i:0{digits}d}" for i in range(block.shape[1])]
            blocks.append(pd.DataFrame((block / scale).astype("float32"), index=X.index, columns=names))
        return pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=X.index)


PERIODS = {"month": 12, "day": 30, "hour": 24, "weekday": 7}
"""The period of each cyclic date part, as skrub's ``DatetimeEncoder`` sets it."""


@element("datetime_parts", version=1)
@dataclass(frozen=True)
class DatetimeParts(FeatureStep):
    """Year, seconds since 1970 and the cyclic month, day, hour and weekday of each datetime column.

    The hour is left out for a column whose train values are all dates. A missing time gives missing parts.
    The columns equal those of skrub's ``DatetimeEncoder(add_weekday=True, periodic_encoding="circular")``.
    """

    scope: ClassVar[Scope] = "split"
    acts_on: ClassVar[str | None] = "features-datetime"

    def consumes(self, info: TaskInfo) -> list[str]:
        return info.columns("datetime")

    def width(self, info: TaskInfo) -> int:
        return (2 + 2 * len(PERIODS)) * len(self.consumes(info))  # the year, the seconds and two per cyclic part

    def fit(self, X: pd.DataFrame, info: TaskInfo, y: pd.Series | None = None) -> dict:
        state = {}
        for col in X:
            times = _as_datetime(X[col]).dropna()
            state[col] = bool(times.dt.tz is not None or (times.dt.normalize() != times).any())
        return state

    def transform(self, X: pd.DataFrame, state: dict) -> pd.DataFrame:
        out = {}
        for col in X:
            times = _as_datetime(X[col])
            epoch = pd.Timestamp("1970-01-01", tz="UTC" if times.dt.tz is not None else None)
            out[f"{col}_year"] = times.dt.year
            out[f"{col}_total_seconds"] = (times - epoch) / pd.Timedelta(1, unit="s")
            parts = {"month": times.dt.month, "day": times.dt.day, "weekday": times.dt.day_of_week + 1}
            if state[col]:
                parts = {
                    "month": parts["month"],
                    "day": parts["day"],
                    "hour": times.dt.hour,
                    "weekday": parts["weekday"],
                }
            for part, values in parts.items():
                angle = values / PERIODS[part] * 2 * np.pi
                out[f"{col}_{part}_circular_0"], out[f"{col}_{part}_circular_1"] = np.sin(angle), np.cos(angle)
        return pd.DataFrame(out, index=X.index).astype("float32")


def _as_datetime(column: pd.Series) -> pd.Series:
    return column.dt.to_timestamp() if isinstance(column.dtype, pd.PeriodDtype) else column


NUMERIC_AGGREGATES = ("mean", "std", "min", "max", "last")
OTHER_AGGREGATES = ("count", "last", "nunique")


@element("group_context", version=3)
@dataclass(frozen=True)
class GroupContext(FeatureStep):
    """Aggregates over the rows of a row's group, as far as the task's grouping context allows.

    ``none``: the step does nothing. ``all_rows``: every row of the group that is given in the same call.
    ``past_rows``: the rows of the group up to the row's own time, itself and ties included. Numeric columns
    give mean, standard deviation, minimum, maximum and last value, other columns give count, last value and
    number of distinct values. The last value needs a time that orders the rows of a group: without one it would
    be whichever row comes last in the call, so it is left out. Among rows of one time the largest value is the
    last, so the order of the rows in the call changes no aggregate. The ``n_top`` aggregates with the largest variance on the train rows are kept
    (no label is read), named ``<column>_<aggregate>``, next to the columns themselves.
    """

    n_top: int = 50
    scope: ClassVar[Scope] = "split"
    reads_unit_rows: ClassVar[bool] = True
    cached: ClassVar[bool] = True

    def consumes(self, info: TaskInfo) -> list[str]:
        if info.grouping_context == "none":
            return []
        return info.columns("numeric") + info.columns("categorical")

    def width(self, info: TaskInfo) -> int:
        read = len(self.consumes(info))
        return read + min(self.n_top, len(NUMERIC_AGGREGATES) * read)

    def fit(self, X: pd.DataFrame, info: TaskInfo, y: pd.Series | None = None) -> dict:
        if getattr(info.column_roles, "group_time_of", None) == "label":
            raise ValueError(
                "The group time of this task dates the label, which is no input at prediction time: a row's group "
                "rows would be ordered by a time the test rows do not have. The task needs the time a prediction "
                "is made (grouping.prediction_time), which the task's column roles do not carry yet."
            )
        past = info.grouping_context == "past_rows"
        if past and X[TIME_KEY].isna().all():
            raise ValueError("The grouping context past_rows needs a time that orders the rows of a group.")
        ordered = X[TIME_KEY].notna().any()
        variance = {}
        for col in X.columns.drop([UNIT_KEY, TIME_KEY]):
            numeric = pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col])
            for aggregate in NUMERIC_AGGREGATES if numeric else OTHER_AGGREGATES:
                if aggregate == "last" and not ordered:
                    continue
                values = _aggregate(X, col, aggregate, past=past)
                if not pd.api.types.is_numeric_dtype(values):
                    codes = pd.factorize(values)[0].astype(float)
                    values = pd.Series(np.where(codes < 0, np.nan, codes))
                variance[(col, aggregate)] = float(f"{values.astype(float).var():.12g}")  # ties rank by name
        ranked = sorted(variance, key=lambda k: (-np.nan_to_num(variance[k], nan=-np.inf), f"{k[0]}_{k[1]}"))
        return {"past": past, "selected": ranked[: self.n_top]}

    def transform(self, X: pd.DataFrame, state: dict) -> pd.DataFrame:
        made = {f"{col}_{agg}": _aggregate(X, col, agg, past=state["past"]) for col, agg in state["selected"]}
        return pd.concat([X.drop(columns=[UNIT_KEY, TIME_KEY]), pd.DataFrame(made, index=X.index)], axis=1)


@element("group_key", version=1)
@dataclass(frozen=True)
class GroupKey(FeatureStep):
    """The group of each row as the column :data:`GROUP_KEY`, for a method that reads group keys.

    A group can be a feature when a model wants it. A pipeline that adds the step hands the group to a method
    that states it reads group keys (an AutoGluon model class with ``uses_group_key``), at fit and at predict;
    every other model never sees the column. No default pipeline holds the step, so a method gets it as an
    entrant of its own, and that entrant's certificate is made with the step (``respects_groups`` with the
    pipeline that hands the key). The step writes its column on a task with groups whose rows have labels of
    their own (``group_labels == "per_sample"``). On every other task it does nothing: without groups there is
    no key, and where a group has one label the group is what is predicted.

    The column holds a 64-bit hash of the group's name. Rows of one group share a value, a group has the same
    value at fit and at predict, and a group the fit did not see has a value the fit did not see. The names
    themselves stay with the task, so a method reads which rows belong together and nothing a name says. The
    value of a row depends on its own group alone, whatever rows come with it.
    """

    scope: ClassVar[Scope] = "row"
    reads_unit_rows: ClassVar[bool] = True
    acts_on: ClassVar[str | None] = "grouped-label-per-row"

    def consumes(self, info: TaskInfo) -> list[str]:
        return []

    def adds(self, info: TaskInfo) -> list[str]:
        roles = info.column_roles
        return [GROUP_KEY] if roles.group and roles.group_labels == "per_sample" else []

    def transform(self, X: pd.DataFrame, state: object = None) -> pd.DataFrame:
        return pd.DataFrame({GROUP_KEY: group_key_codes(X[UNIT_KEY])}, index=X.index)


def group_key_codes(groups: pd.Series) -> np.ndarray:
    """A 64-bit hash of each group name as ``int64``: equal for equal names, in any process and any frame.

    Names are hashed as text, so ``7`` and ``"7"`` are one group; a missing name is the group ``<NA>``.
    """
    names = groups.astype("string").fillna("<NA>").to_numpy(dtype=object)
    return pd.util.hash_array(names).view(np.int64)


def _aggregate(X: pd.DataFrame, col: str, aggregate: str, *, past: bool) -> pd.Series:
    """One aggregate of ``col`` over the rows of each row's unit, on the index of ``X``."""
    if X[TIME_KEY].notna().any():
        # ``last`` is the newest row of the unit, and among rows of one time the one with the largest value
        order = np.lexsort((np.arange(len(X)), _value_rank(X[col]), X[TIME_KEY].to_numpy()))
    else:
        order = np.arange(len(X))
    ordered = X.iloc[order]
    by = ordered.groupby(UNIT_KEY, sort=False, observed=True, dropna=False)[col]
    if not past:
        values = by.transform(aggregate)
    else:
        values = _running(ordered, by, col, aggregate)
        ties = [ordered[UNIT_KEY], ordered[TIME_KEY]]  # rows of one unit at one time see each other
        values = values.groupby(ties, sort=False, observed=True, dropna=False).transform("last")
    return values.reindex(X.index)


def _value_rank(column: pd.Series) -> np.ndarray:
    """The order of the values of a column, missing values first; text and categories by their text."""
    numeric = pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
    values = column if numeric else column.astype("string")
    return values.rank(method="dense", na_option="top").to_numpy()


def _running(ordered: pd.DataFrame, by: Any, col: str, aggregate: str) -> pd.Series:
    """``aggregate`` of ``col`` over the rows of the unit up to each row, in the order of ``ordered``."""
    column = ordered[col]
    if aggregate == "count":
        return column.notna().groupby(ordered[UNIT_KEY], sort=False, observed=True, dropna=False).cumsum()
    if aggregate == "last":
        return by.ffill()
    if aggregate == "nunique":
        first = column.notna() & ~ordered.duplicated([UNIT_KEY, col])
        return first.groupby(ordered[UNIT_KEY], sort=False, observed=True, dropna=False).cumsum()
    if aggregate in ("min", "max"):
        return getattr(by, f"cum{aggregate}")().groupby(ordered[UNIT_KEY], sort=False, dropna=False).ffill()
    running = getattr(by.expanding(min_periods=1), aggregate)()
    return running.reset_index(level=0, drop=True).reindex(ordered.index)
