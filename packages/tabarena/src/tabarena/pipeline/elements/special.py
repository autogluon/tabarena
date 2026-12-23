"""Feature steps for SMILES columns and spectra. Nothing here imports Data Foundry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from tabarena.pipeline.element import element
from tabarena.pipeline.elements.features import FeatureStep, Scope

if TYPE_CHECKING:
    from data_foundry.task import TaskInfo

MACCS_KEYS = 166
"""The MACCS keys in RDKit's fingerprint; its bit 0 is unused and left out."""
RDKIT_2D = 217
"""The 2D descriptors of RDKit's ``Descriptors.descList``, for the width of the step before RDKit is imported."""
MS_HALF_WINDOW = 10
"""Savitzky-Golay smoothing of a raw mass spectrum: a 21-point window (MALDIquant's vignette)."""
MS_POLYORDER = 3
MS_SNIP_ITERATIONS = 100
"""Iterations of the SNIP baseline of a raw mass spectrum (MALDIquant's vignette)."""


@element("smiles_descriptors", version=1)
@dataclass(frozen=True)
class SmilesDescriptors(FeatureStep):
    """RDKit 2D descriptors, MACCS keys and ECFP4 counts of one molecule, per SMILES column.

    The columns are ``<column>.rdkit_<descriptor>`` (``Ipc`` as ``Ipc_log10`` = log10(1 + Ipc)), ``<column>.maccs_1``
    to ``<column>.maccs_166`` and ``<column>.ecfp4_0`` to ``<column>.ecfp4_<size - 1>``, all float32. A SMILES that is
    missing or does not parse gives a row of missing values, and so does a descriptor RDKit cannot compute.
    """

    blocks: tuple[str, ...] = ("rdkit2d", "maccs", "ecfp4")
    ecfp_size: int = 1024
    scope: ClassVar[Scope] = "value"
    cached: ClassVar[bool] = True
    acts_on: ClassVar[str | None] = "modality-molecules"

    def consumes(self, info: TaskInfo) -> list[str]:
        return info.columns("smiles")

    def width(self, info: TaskInfo) -> int:
        per_block = {"rdkit2d": RDKIT_2D, "maccs": MACCS_KEYS, "ecfp4": self.ecfp_size}
        return sum(per_block.get(block, 0) for block in self.blocks) * len(self.consumes(info))

    def transform(self, X: pd.DataFrame, state: object = None) -> pd.DataFrame:
        return pd.concat([self._encode(X[col]).add_prefix(f"{col}.") for col in X], axis=1)

    def _encode(self, smiles: pd.Series) -> pd.DataFrame:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

        RDLogger.DisableLog("rdApp.*")
        values = pd.Index(pd.unique(smiles.dropna().astype(str)), dtype="object")
        parsed = {value: Chem.MolFromSmiles(value) for value in values}
        index = pd.Index([value for value, molecule in parsed.items() if molecule is not None], dtype="object")
        molecules = [parsed[value] for value in index]
        parts = []
        for block in self.blocks:
            if block == "rdkit2d":
                names = [f"rdkit_{'Ipc_log10' if name == 'Ipc' else name}" for name, _ in Descriptors.descList]
                rows = pd.DataFrame(
                    [Descriptors.CalcMolDescriptors(m) for m in molecules], index=index, dtype="float64"
                )
                if "Ipc" in rows:
                    rows["Ipc"] = np.log10(1 + rows["Ipc"])
                rows = rows.where(np.isfinite(rows)).reindex(columns=[name for name, _ in Descriptors.descList])
                rows.columns = names
            elif block == "maccs":
                names = [f"maccs_{i}" for i in range(1, MACCS_KEYS + 1)]
                rows = pd.DataFrame(
                    [list(MACCSkeys.GenMACCSKeys(m))[1:] for m in molecules], index=index, columns=names
                )
            elif block == "ecfp4":
                morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=self.ecfp_size)
                counts = np.array([morgan.GetCountFingerprintAsNumPy(m) for m in molecules]).reshape(
                    len(molecules), self.ecfp_size
                )
                rows = pd.DataFrame(counts, index=index, columns=[f"ecfp4_{i}" for i in range(self.ecfp_size)])
            else:
                raise ValueError(f"Unknown SMILES block {block!r}; known: rdkit2d, maccs, ecfp4.")
            parts.append(rows.astype("float32"))
        table = pd.concat(parts, axis=1)
        out = table.reindex(smiles.astype(object).where(smiles.notna(), None).map(lambda v: v if v is None else str(v)))
        out.index = smiles.index
        return out


@element("spectrum_basic", version=1)
@dataclass(frozen=True)
class SpectrumBasic(FeatureStep):
    """Raw mass spectra: square root, smoothing, baseline removal, scaling by the total. Other spectra pass.

    The chain is MALDIquant's: the square root (a negative intensity counts as 0), Savitzky-Golay smoothing
    (21 points, order 3), the SNIP baseline (100 iterations) removed, and each spectrum divided by its total ion
    current. A spectrum with a missing value comes out missing. The step reads the kind of each spectrum from
    the task, never the dataset.
    """

    scope: ClassVar[Scope] = "row"
    cached: ClassVar[bool] = True
    acts_on: ClassVar[str | None] = "modality-spectra"

    def consumes(self, info: TaskInfo) -> list[str]:
        return info.columns("spectrum")

    def fit(self, X: pd.DataFrame, info: TaskInfo, y: pd.Series | None = None) -> list:
        raw = [
            s for s in info.special if s.kind == "spectrum" and (s.technique, s.state) == ("mass_spectrometry", "raw")
        ]
        return [(list(s.columns), list(s.axis)) for s in raw if set(s.columns) <= set(X.columns)]

    def transform(self, X: pd.DataFrame, state: list) -> pd.DataFrame:
        if not state:
            return X
        out = X.copy()
        for columns, axis in state:
            out[columns] = sqrt_smooth_baseline_tic(X[columns].to_numpy(dtype="float64", na_value=np.nan), axis)
        return out


def sqrt_smooth_baseline_tic(values: np.ndarray, axis: list[float]) -> np.ndarray:
    """MALDIquant's preprocessing of raw mass spectra, one spectrum per row, positions ``axis`` on the m/z axis."""
    from scipy.signal import savgol_filter

    positions = np.asarray(axis, dtype="float64")
    if positions.shape != (values.shape[1],) or np.any(np.diff(positions) <= 0):
        raise ValueError(
            f"The axis has {positions.size} positions for {values.shape[1]} columns, or does not increase."
        )
    if values.shape[1] < 2 * MS_HALF_WINDOW + 1:
        raise ValueError(
            f"A raw mass spectrum needs {2 * MS_HALF_WINDOW + 1} columns to smooth, got {values.shape[1]}."
        )
    complete = np.isfinite(values).all(axis=1)
    out = np.full_like(values, np.nan)
    rows = np.sqrt(np.clip(values[complete], 0.0, None))
    rows = savgol_filter(rows, window_length=2 * MS_HALF_WINDOW + 1, polyorder=MS_POLYORDER, axis=1, mode="interp")
    rows = rows - snip_baseline(rows, MS_SNIP_ITERATIONS)
    total = ((rows[:, 1:] + rows[:, :-1]) / 2.0 * np.diff(positions)).sum(axis=1)[:, None]
    out[complete] = np.divide(rows, total, out=np.zeros_like(rows), where=total > 0)
    return out


def snip_baseline(values: np.ndarray, iterations: int) -> np.ndarray:
    """The SNIP baseline of each row (Ryan et al. 1988), with the window shrinking from ``iterations`` to 1.

    For a half window ``k``, every point from ``k`` to the end minus ``k`` becomes the smaller of itself and the
    mean of its two neighbours ``k`` points away, all taken from the previous pass.
    """
    baseline = np.array(values, dtype="float64", copy=True)
    n = baseline.shape[1]
    for k in range(min(iterations, (n - 1) // 2), 0, -1):
        mean = (baseline[:, : n - 2 * k] + baseline[:, 2 * k :]) / 2.0
        baseline[:, k : n - k] = np.minimum(baseline[:, k : n - k], mean)
    return baseline
