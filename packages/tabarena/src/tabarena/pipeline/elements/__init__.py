"""The stages of a run's pipeline that a method or a study can replace, one module per stage.

- :mod:`.sampler`: which rows of the train side a method may learn from.
- :mod:`.features` and :mod:`.special`: feature steps that run before a method is fitted (text, dates, group
  context, SMILES, spectra), with the feature cache for the costly ones.
- :mod:`.validation`: the inner validation splits a method fits and validates on.
- :mod:`.weighting`: how training weights reach a method that cannot use them.
- :mod:`.calibration`: rescaling a method's probabilities after the fit.
- :mod:`.decision`: labels from probabilities, for metrics that take labels.
- :mod:`.final`: which model predicts the test rows.

To add an element, write it as a frozen dataclass in the module of its stage (or a new module here), register it
with ``@element(id, version=1)`` from :mod:`tabarena.pipeline.element`, make it pass the suite of its stage in
:mod:`tabarena.pipeline.checks`, and export it from :mod:`tabarena.pipeline`. A record names an element by its id and
version, not by its module, so an element's version goes up whenever its output changes.

The machinery around the elements stays one level up: the pipeline that holds one element per stage
(:mod:`tabarena.pipeline.pipeline`), the registry (:mod:`tabarena.pipeline.element`), the checks, the feature cache,
the AutoGluon adapter and the fit of calibration and decision rule (:mod:`tabarena.pipeline.post`).
"""
