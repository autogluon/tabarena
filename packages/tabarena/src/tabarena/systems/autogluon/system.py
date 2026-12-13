from __future__ import annotations

import shutil
import tempfile
from typing import TYPE_CHECKING

from tabarena.legacy.benchmark.exec_models import ExternalSystemModel

if TYPE_CHECKING:
    import pandas as pd
    from autogluon.core.metrics import Scorer

    from tabarena.legacy.benchmark.task.metadata import ValidationMetadata


class AutoGluonSystemModel(ExternalSystemModel):
    """AutoGluon's ``TabularPredictor`` benchmarked as a system.

    Init hyperparameters (each a per-config knob for the system generator):

    * ``preset`` — the AutoGluon preset to fit, e.g. ``"best_quality"`` / ``"extreme_quality"``.
    * ``path`` — where the predictor writes its artifacts. ``None`` (default) uses a temp dir
      that :meth:`cleanup` removes after the fit.

    The compute and time budgets are not init knobs: the runner passes them per split into
    :meth:`_fit_system`, so every system on the leaderboard is held to the same constraints.

    Environment work is the system's own: TabArena runs no warm-up, checkpoint prefetch or
    persist step for it, so the preset's foundation models (TabICL, TabDPT, Nori, TabPFN-3)
    download on a cold Hugging Face cache inside the timed fit and the timed predict loads the
    ensemble from disk the way ``TabularPredictor`` ships. A maintainer who wants those costs out
    of the timers warms the cache on the head node before the campaign (fit the preset once on a
    small dataset) and uses a preset that persists; the benchmark setup's ``offline_weights="auto"``
    stays off while a system is selected.

    Codebase: https://github.com/autogluon/autogluon
    """

    # The presets bag and fit folds in parallel through Ray.
    uses_ray = True

    def __init__(self, *, preset: str = "best_quality", path: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self.preset = preset
        self.path = path
        self._predictor = None
        self._predictor_path: str | None = None
        self._trained: dict = {}

    def _fit_system(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        target_name: str,
        problem_type: str,
        eval_metric: Scorer,
        validation_metadata: ValidationMetadata,
        num_cpus: int | None,
        num_gpus: int | None,
        memory_limit: float | None,
        time_limit: float | None,
        random_state: int | None,
    ):
        """Fit a ``TabularPredictor`` on all the training data.

        See the parent ``ExternalSystemModel._fit_system`` docstring for the full argument
        contract. AutoGluon carves its own validation split out of ``X``, so none is passed in.
        """
        from autogluon.tabular import TabularPredictor

        # Materialize the label as a column named `target_name` -- the task's real target name
        # when known -- so its semantic meaning is preserved. `X` is ours to edit in place (the
        # base handled the copy-vs-in-place decision) and `y` shares its index.
        X[target_name] = y

        self._predictor_path = self.path or tempfile.mkdtemp(prefix="tabarena_autogluon_")
        self._predictor = TabularPredictor(
            label=target_name,
            problem_type=problem_type,
            eval_metric=eval_metric,
            path=self._predictor_path,
            verbosity=2,  # the log of the fit is what a failed run is read from
        ).fit(
            X,
            presets=self.preset,
            num_cpus=num_cpus,
            num_gpus=num_gpus,
            memory_limit=memory_limit,
            time_limit=time_limit,
        )
        self._trained = trained_models(self._predictor.model_names(), self._predictor.model_best)
        return self

    def get_metadata(self) -> dict:
        """The preset and the models the fit trained, counted by family, for the record of the run.

        AutoGluon skips a model whose fit raises, or that its time does not reach, and goes on. A family that
        is missing here was therefore not trained on the task, although the run passed.
        """
        return {"preset": self.preset, **self._trained}

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        return self._predictor.predict(X)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._predictor.predict_proba(X)

    def cleanup(self):
        # Only remove a directory we created: an explicit `path` belongs to the caller.
        if self._predictor_path and self.path is None:
            shutil.rmtree(self._predictor_path, ignore_errors=True)


def trained_models(names: list[str], best: str | None) -> dict:
    """The models of a fitted predictor by family: the part of a model's name before its first underscore.

    AutoGluon names the variants of a model in that part (``LightGBMXT``, ``RandomForestGini``), so each variant
    counts as a family of its own.
    """
    families: dict[str, int] = {}
    for name in names:
        family = name.split("_")[0]
        families[family] = families.get(family, 0) + 1
    return {"n_models": len(names), "models": dict(sorted(families.items())), "best_model": best}
