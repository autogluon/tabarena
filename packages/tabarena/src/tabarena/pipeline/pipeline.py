"""The pipeline of a run: one element per stage, each with a default that a method or a study can replace."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tabarena.pipeline.element import ElementRef, from_ref, ref_of
from tabarena.pipeline.elements.calibration import Calibrator, Temperature
from tabarena.pipeline.elements.decision import DecisionRule, Threshold
from tabarena.pipeline.elements.features import DatetimeParts, FeatureSteps, GroupContext, TfidfText, Types
from tabarena.pipeline.elements.final import Auto, FinalModel
from tabarena.pipeline.elements.sampler import ContainerSample, RowSampler
from tabarena.pipeline.elements.special import SmilesDescriptors, SpectrumBasic
from tabarena.pipeline.elements.validation import DefaultValidation, ValidationSplitter
from tabarena.pipeline.elements.weighting import PassOrResample, Weighting
from tabarena.pipeline.post import FittedPost, fit_post, stored_post

if TYPE_CHECKING:
    from collections.abc import Mapping

    from data_foundry.task import TaskInfo, TrainData

    from tabarena.method import Validation

DEFAULT_FEATURES = FeatureSteps(
    (
        ("types", Types()),
        ("text", TfidfText()),
        ("datetime", DatetimeParts()),
        ("smiles", SmilesDescriptors()),
        ("spectrum", SpectrumBasic()),
        ("group_context", GroupContext()),
    )
)
"""The feature steps of a model: the rows reach its fit with these applied."""
NO_FEATURES = FeatureSteps(())
"""No feature step: the method receives the columns of the container."""
NONE_REF = ElementRef("none", 1, {})
"""How a record stores a stage that is switched off."""


@dataclass(frozen=True)
class Pipeline:
    """The seven replaceable elements of a run."""

    # The defaults are frozen dataclasses, so one shared instance per default is safe.
    sampler: RowSampler = ContainerSample()  # noqa: RUF009
    validation: ValidationSplitter = DefaultValidation()  # noqa: RUF009
    final: FinalModel = Auto()  # noqa: RUF009
    features: FeatureSteps = DEFAULT_FEATURES
    weighting: Weighting = PassOrResample()  # noqa: RUF009
    calibration: Calibrator | None = Temperature()  # noqa: RUF009
    decision: DecisionRule | None = Threshold()  # noqa: RUF009

    def replace(self, **elements: Any) -> Pipeline:
        """The same pipeline with other elements under the given names."""
        return dataclasses.replace(self, **elements)

    def with_params(self, params: dict[str, Any]) -> Pipeline:
        """The same pipeline with parameters set by dotted keys.

        ``validation.folds`` sets a parameter of an element, ``features.text.n_components`` one of a feature
        step. A key that names an element alone takes the element, its reference, or ``None``.
        """
        out = self
        for key, value in params.items():
            name, _, rest = key.partition(".")
            current = getattr(out, name)
            if not rest:
                new = from_ref(value) if isinstance(value, (ElementRef, dict)) else value
            elif name == "features":
                step, _, param = rest.partition(".")
                new = current.swap(step, dataclasses.replace(current[step], **{param: value}))
            else:
                new = dataclasses.replace(current, **{rest: value})
            out = out.replace(**{name: new})
        return out

    def refs(self) -> dict[str, ElementRef]:
        """Every element as a record stores it."""
        elements = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        return {name: NONE_REF if e is None else ref_of(e) for name, e in elements.items()}

    @classmethod
    def from_refs(cls, refs: dict[str, ElementRef | dict]) -> Pipeline:
        """Rebuild a recorded pipeline. Every element has to be registered at the version the record names."""
        refs = {name: ElementRef(**ref) if isinstance(ref, dict) else ref for name, ref in refs.items()}
        return cls(**{name: None if ref == NONE_REF else from_ref(ref) for name, ref in refs.items()})

    @classmethod
    def post_from_refs(cls, refs: dict[str, ElementRef | dict]) -> Pipeline:
        """The calibration and the decision rule of a recorded pipeline; its other elements are not rebuilt.

        Stored predictions are post-processed and scored again with these two alone (:meth:`fit_post`,
        :meth:`stored_post`). A record of an earlier run can name a feature step or a sampler at a version that
        is no longer registered, and it is read all the same. The other places hold the defaults, which say
        nothing about the record.
        """
        return cls.from_refs({name: refs[name] for name in POST_ELEMENTS if name in refs})

    def fit_post(self, validation: Validation | None, train: TrainData, *, seed: int = 0) -> FittedPost:
        """Fit calibration and the decision rule on the validated rows; each is kept only when it helps."""
        return fit_post(self.calibration, self.decision, validation, train, seed=seed)

    def stored_post(self, params: dict[str, Any], info: TaskInfo) -> FittedPost:
        """Calibration and the decision rule of a finished run, from the fitted states its record stores."""
        return stored_post(self.calibration, self.decision, params, info)


POST_ELEMENTS = ("calibration", "decision")
"""The elements that turn a stored prediction into the scored one."""
DEFAULT_PIPELINE = Pipeline()
"""The pipeline of a model that states nothing else."""
SYSTEM_PIPELINE = Pipeline(features=NO_FEATURES, calibration=None, decision=None)
"""The pipeline of a system: it does its own feature work and its own post-processing."""


def _other(name: str, ref: dict | None, default: dict | None) -> str | None:
    """The tag of one element against the default of its place, or ``None`` when it is the default.

    Two elements are the same when their id and their parameters are. A version says how one element changed
    over time, which is a matter of the method's version and no choice of the method.
    """
    if ref is not None and ref["id"] == NONE_REF.id:
        ref = None
    if default is not None and default["id"] == NONE_REF.id:
        default = None
    if ref is None:
        return None if default is None else f"{name}: none"
    if default is None or ref["id"] != default["id"]:
        return f"{name}: {ref['id']}"
    plain = {key: json.dumps(value, sort_keys=True, default=str) for key, value in ref["params"].items()}
    usual = {key: json.dumps(value, sort_keys=True, default=str) for key, value in default["params"].items()}
    changed = [f"{key}={json.loads(value)}" for key, value in sorted(plain.items()) if usual.get(key) != value]
    return f"{name}: {ref['id']} ({', '.join(changed)})" if changed else None


def departures(refs: Mapping[str, ElementRef | dict], default: Pipeline = DEFAULT_PIPELINE) -> tuple[str, ...]:
    """The elements of a recorded pipeline that are not the ones of ``default``, each as a tag that names it.

    A tag is ``<stage>: <element id>``, with the changed parameters in brackets when the element is the default
    one under other parameters, and ``<stage>: none`` for a stage that is switched off. A feature step is named
    as ``features.<step>``. A stage the record does not state counts as the default.

    Args:
        refs: The elements of a run as its record stores them (:meth:`Pipeline.refs`).
        default: The pipeline a method has when it states nothing: the one of a model, or the one of a system.
    """
    usual = {name: dataclasses.asdict(ref) for name, ref in default.refs().items()}
    tags = []
    for name, ref in refs.items():
        ref = dataclasses.asdict(ref) if isinstance(ref, ElementRef) else dict(ref)
        if name not in usual:
            tags.append(f"{name}: {ref['id']}")
        elif name == "features" and ref["id"] == usual[name]["id"]:
            steps = dict(ref["params"]["steps"])
            known = dict(usual[name]["params"]["steps"])
            tags += [_other(f"features.{step}", steps.get(step), known.get(step)) for step in [*known, *steps]]
        else:
            tags.append(_other(name, ref, usual[name]))
    return tuple(dict.fromkeys(tag for tag in tags if tag is not None))
