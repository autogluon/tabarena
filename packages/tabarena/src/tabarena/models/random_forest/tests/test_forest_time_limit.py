"""The forest models keep to a time limit: a fit cannot be stopped, so the first trees tell how many fit."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from autogluon.common.utils.resource_utils import ResourceManager
from autogluon.core.models.abstract import abstract_model
from autogluon.core.utils.exceptions import TimeLimitExceeded

from tabarena.models.extra_trees.model import XTModel
from tabarena.models.random_forest import model as rf_model
from tabarena.models.random_forest.model import RFModel

# The id is not the problem type: the suite skips every test with the keyword "regression" unless asked for them.
VALUE_OR_BINARY = [pytest.param("regression", id="value"), "binary"]
MACHINE_CPUS = 256


def _data(problem_type: str) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
    signal = X["a"] + 0.5 * X["b"] + rng.normal(scale=0.1, size=len(X))
    if problem_type == "regression":
        return X, signal
    if problem_type == "binary":
        return X, (signal > 0).astype(int)
    return X, pd.Series(pd.cut(signal, 3, labels=False))


def _model(model_cls, tmp_path, problem_type: str, **hyperparameters):
    metric = {"regression": "rmse", "binary": "accuracy", "multiclass": "accuracy"}[problem_type]
    return model_cls(
        path=str(tmp_path),
        name="forest",
        problem_type=problem_type,
        eval_metric=metric,
        hyperparameters=hyperparameters,
    )


@pytest.fixture
def clock(monkeypatch):
    """A clock on which a forest takes `seconds_per_round` for every round of trees it fits, and nothing else.

    A round is one tree per thread of the forest (`n_jobs`). A forest with more threads than the `cpus` it has
    advances all its trees together, `cpus` trees per `seconds_per_round`, and no tree takes less than that.
    """
    state = SimpleNamespace(now=1000.0, seconds_per_round=1.0, cpus=MACHINE_CPUS, fits=[])
    for module in (rf_model, abstract_model):  # the model's `fit` takes what it spent itself off the limit
        monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: state.now))
    # The CPUs a fit is given do not depend on the machine of the test.
    monkeypatch.setattr(ResourceManager, "get_cpu_count", staticmethod(lambda *args, **kwargs: MACHINE_CPUS))

    def timed(model_cls):
        original = model_cls.fit

        def fit(self, X, y, **kwargs):
            before = len(getattr(self, "estimators_", []))
            fitted = original(self, X, y, **kwargs)
            trees = self.n_estimators - before
            state.fits.append(trees)
            rounds = max(trees / state.cpus, 1.0) if state.cpus < self.n_jobs else math.ceil(trees / self.n_jobs)
            state.now += rounds * state.seconds_per_round
            return fitted

        monkeypatch.setattr(model_cls, "fit", fit)

    state.timed = timed
    return state


@pytest.mark.parametrize("model_cls", [RFModel, XTModel])
@pytest.mark.parametrize("problem_type", ["regression", "binary", "multiclass"])
def test_forest__with_a_time_limit__fits_the_trees_there_is_time_for(model_cls, problem_type, tmp_path, clock):
    X, y = _data(problem_type)
    model = _model(model_cls, tmp_path, problem_type, n_estimators=300, n_jobs=1)
    clock.timed(model._get_model_type())
    start = clock.now

    model.fit(X=X, y=y, time_limit=100)

    assert clock.fits == [4, 96], "four test trees, then the trees the rest of the limit has time for"
    assert model.model.n_estimators == 100 and model.params_trained["n_estimators"] == 100
    assert clock.now - start == 100


@pytest.mark.parametrize("problem_type", VALUE_OR_BINARY)
def test_forest__without_a_time_limit__fits_in_one_call(problem_type, tmp_path, clock):
    X, y = _data(problem_type)
    model = _model(RFModel, tmp_path, problem_type, n_estimators=300, n_jobs=1)
    clock.timed(model._get_model_type())

    model.fit(X=X, y=y)

    assert clock.fits == [300]


@pytest.mark.parametrize("problem_type", VALUE_OR_BINARY)
def test_forest__without_time_for_the_minimum_of_trees__is_skipped(problem_type, tmp_path, clock):
    X, y = _data(problem_type)
    model = _model(RFModel, tmp_path, problem_type, n_estimators=300, n_jobs=1)
    clock.timed(model._get_model_type())

    with pytest.raises(TimeLimitExceeded):
        model.fit(X=X, y=y, time_limit=20)  # time for 20 trees, and a forest starts at 40

    assert clock.fits == [4]


def test_forest__with_threads__tests_one_round_and_counts_whole_rounds(tmp_path, clock):
    """Eight threads fit eight trees in the time of one, so the test is a round of eight and the rest are rounds."""
    X, y = _data("regression")
    model = _model(RFModel, tmp_path, "regression", n_estimators=300, n_jobs=8)
    clock.timed(model._get_model_type())
    clock.seconds_per_round = 2.0
    start = clock.now

    model.fit(X=X, y=y, time_limit=21)  # the test round, then time for nine more rounds and a rest

    assert clock.fits == [8, 72]
    assert model.model.n_estimators == 80
    assert clock.now - start == 20


def test_forest__without_time_for_a_second_round__keeps_the_test_trees(tmp_path, clock):
    X, y = _data("regression")
    model = _model(RFModel, tmp_path, "regression", n_estimators=300, n_jobs=40)
    clock.timed(model._get_model_type())
    clock.seconds_per_round = 10.0

    model.fit(X=X, y=y, time_limit=15)

    assert clock.fits == [40], "one round of 40 trees is a forest; a second round does not fit and nothing is refit"
    assert model.model.n_estimators == 40 and model.params_trained["n_estimators"] == 40


def test_forest__with_more_threads_than_a_forest_needs_trees__tests_the_minimum_of_trees(tmp_path, clock):
    """The test stops at the fewest trees a forest may have, and a round of all threads is counted from it
    as if the idle threads added nothing.
    """
    X, y = _data("regression")
    model = _model(RFModel, tmp_path, "regression", n_estimators=300, n_jobs=80)
    clock.timed(model._get_model_type())
    clock.seconds_per_round = 10.0
    start = clock.now

    model.fit(X=X, y=y, time_limit=55)  # the test takes 10, so a round of 80 counts as 20: time for two

    assert clock.fits == [40, 160]
    assert model.model.n_estimators == 200
    assert clock.now - start == 30


def test_forest__whose_test_trees_take_longer_than_the_limit__is_skipped(tmp_path, clock):
    X, y = _data("regression")
    model = _model(RFModel, tmp_path, "regression", n_estimators=300, n_jobs=40)
    clock.timed(model._get_model_type())
    clock.seconds_per_round = 10.0

    with pytest.raises(TimeLimitExceeded):
        model.fit(X=X, y=y, time_limit=5)

    assert clock.fits == [40]


@pytest.mark.parametrize(("time_limit", "fits"), [(25, [32, 18]), (15, TimeLimitExceeded)])
def test_forest__of_few_trees_on_many_threads__is_tested_too(time_limit, fits, tmp_path, clock):
    """50 trees on 32 threads are two rounds, and the limit is read after the first."""
    X, y = _data("regression")
    model = _model(RFModel, tmp_path, "regression", n_estimators=50, n_jobs=32)
    clock.timed(model._get_model_type())
    clock.seconds_per_round = 10.0

    if fits is TimeLimitExceeded:
        with pytest.raises(TimeLimitExceeded):  # one round is 32 trees, and a forest starts at 40
            model.fit(X=X, y=y, time_limit=time_limit)
        assert clock.fits == [32]
    else:
        model.fit(X=X, y=y, time_limit=time_limit)
        assert clock.fits == fits and model.model.n_estimators == 50


def test_forest__with_fewer_cpus_than_threads__counts_at_the_pace_of_its_cpus(tmp_path, clock):
    """A fold of a bag has the threads of the machine and a share of its CPUs: the share sets its pace."""
    X, y = _data("regression")
    model = _model(RFModel, tmp_path, "regression", n_estimators=300, n_jobs=96)
    clock.timed(model._get_model_type())
    clock.cpus = 12
    start = clock.now

    model.fit(X=X, y=y, time_limit=10.5, num_cpus=12, num_gpus=0)  # as a bag hands a fold its share

    assert clock.fits == [12, 114]
    assert model.model.n_estimators == 126
    assert clock.now - start == 10.5


def test_forest__with_fewer_cpus_than_threads__does_not_start_trees_it_has_no_time_for(tmp_path, clock):
    """Two more trees would take as long as a tree takes, whatever share of the CPUs they need."""
    X, y = _data("regression")
    model = _model(RFModel, tmp_path, "regression", n_estimators=300, n_jobs=96)
    clock.timed(model._get_model_type())
    clock.cpus = 48
    start = clock.now

    model.fit(X=X, y=y, time_limit=1.05, num_cpus=48, num_gpus=0)

    assert clock.fits == [40]
    assert clock.now - start == 1


@pytest.mark.parametrize(("time_limit", "fits"), [(20, [4, 36]), (5, TimeLimitExceeded)])
def test_forest__of_one_round_after_its_memory_test__is_estimated_tree_by_tree(time_limit, fits, tmp_path, clock):
    """40 multiclass trees on 96 threads: four test trees, and the 36 to come count as nine times their time."""
    X, y = _data("multiclass")
    model = _model(RFModel, tmp_path, "multiclass", n_estimators=40, n_jobs=96)
    clock.timed(model._get_model_type())

    if fits is TimeLimitExceeded:
        with pytest.raises(TimeLimitExceeded):
            model.fit(X=X, y=y, time_limit=time_limit)
        assert clock.fits == [4]
    else:
        model.fit(X=X, y=y, time_limit=time_limit)
        assert clock.fits == fits and model.model.n_estimators == 40


def test_forest__expected_to_be_large__has_its_memory_tested_with_a_time_limit_too(tmp_path, clock, monkeypatch):
    X, y = _data("regression")
    monkeypatch.setattr(RFModel, "_expected_mem_usage", lambda self, *args: 1.0)
    model = _model(RFModel, tmp_path, "regression", n_estimators=300, n_jobs=8)
    clock.timed(model._get_model_type())

    model.fit(X=X, y=y, time_limit=10.5)

    assert clock.fits == [4, 8, 64], "the memory after four trees, the time after a round of eight more"


def test_forest__of_classes_without_a_time_limit__tests_its_memory_only(tmp_path, clock):
    X, y = _data("multiclass")
    model = _model(RFModel, tmp_path, "multiclass", n_estimators=300, n_jobs=8)
    clock.timed(model._get_model_type())

    model.fit(X=X, y=y)

    assert clock.fits == [4, 296]


def test_forest__that_tests_its_memory_first__tests_its_time_on_a_round_after_it(tmp_path, clock):
    """A multiclass forest reads its size after four trees. The time is read after a round of new trees."""
    X, y = _data("multiclass")
    model = _model(RFModel, tmp_path, "multiclass", n_estimators=300, n_jobs=8)
    clock.timed(model._get_model_type())
    start = clock.now

    model.fit(X=X, y=y, time_limit=10.5)

    assert clock.fits == [4, 8, 64]
    assert model.model.n_estimators == 76
    assert clock.now - start == 10


@pytest.mark.parametrize("problem_type", VALUE_OR_BINARY)
def test_forest__with_a_time_limit__has_its_memory_tested_as_without_one(problem_type, tmp_path, clock, monkeypatch):
    """A forest that is expected to be small is not measured, and a time limit does not change that."""
    X, y = _data(problem_type)
    monkeypatch.setattr(RFModel, "_expected_mem_usage", lambda self, *args: 0.0)
    measured = []

    def no_memory() -> int:
        measured.append(True)
        return 1

    monkeypatch.setattr(rf_model, "ResourceManager", SimpleNamespace(get_available_virtual_mem=no_memory))
    model = _model(RFModel, tmp_path, problem_type, n_estimators=300, n_jobs=1)
    clock.timed(model._get_model_type())

    model.fit(X=X, y=y, time_limit=1000)

    assert clock.fits == [4, 296] and not measured


@pytest.mark.parametrize("model_cls", [RFModel, XTModel])
@pytest.mark.parametrize("problem_type", ["regression", "binary"])
def test_forest__with_time_to_spare__is_the_forest_of_a_fit_without_a_limit(model_cls, problem_type, tmp_path):
    X, y = _data(problem_type)
    free = _model(model_cls, tmp_path / "free", problem_type, n_estimators=30, n_jobs=2)
    free.fit(X=X, y=y)
    limited = _model(model_cls, tmp_path / "limited", problem_type, n_estimators=30, n_jobs=2)
    limited.fit(X=X, y=y, time_limit=3600)

    assert limited.model.n_estimators == 30
    if problem_type == "regression":
        np.testing.assert_array_equal(limited.predict(X), free.predict(X))
    else:
        np.testing.assert_array_equal(limited.predict_proba(X), free.predict_proba(X))
