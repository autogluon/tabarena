"""From a release, methods and a budget policy to the work items of a run."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from data_foundry.task import TaskRef

from tabarena.pipeline.element import ElementRef, is_element, ref_of
from tabarena.pipeline.elements.decision import threshold_can_change
from tabarena.pipeline.elements.validation import NoValidation
from tabarena.run.environment import code_sha, lock_hash
from tabarena.run.work import WorkBatch, WorkItem, check_study_name

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from data_foundry.task import TaskSpec

    from tabarena.run.budget import BudgetPolicy
    from tabarena.run.sampled_test import SampledTest


def _n_configs(method: str, configs: int | Mapping[str, int] | None) -> int:
    from tabarena.method import method_entry

    entry = method_entry(method)
    asked = configs.get(method) if isinstance(configs, dict) else configs
    if asked is not None:
        return int(asked)
    if callable(entry.configs):
        raise ValueError(f"{method} generates its configs, so the plan needs their number: configs={{{method!r}: n}}.")
    return len(entry.configs)


def _without_validation(changes: dict | None) -> bool:
    """Whether stored changes switch the validation off."""
    validation = (changes or {}).get("validation")
    return isinstance(validation, dict) and validation.get("id") == NoValidation.element_id


def stored_study(study: Mapping[str, Any] | None) -> dict | None:
    """A study override as an item stores it: every element as its reference, in plain data."""
    if not study:
        return None
    out = {}
    for name, value in study.items():
        ref = ref_of(value) if is_element(value) else value
        out[name] = dataclasses.asdict(ref) if isinstance(ref, ElementRef) else ref
    return out


def plan(
    release: str,
    methods: Sequence[str],
    *,
    policy: BudgetPolicy,
    configs: int | Mapping[str, int] | None = None,
    datasets: Sequence[str] | None = None,
    splits: Callable[[TaskSpec], Sequence[tuple[int, int]]] | None = None,
    seed_replicates: Sequence[int] = (0,),
    study: dict | None = None,
    pipelines: Mapping[str, dict] | None = None,
    study_name: str = "",
    test_sample: SampledTest | None = None,
    on_demand_above_s: float | None = None,
    store: str | Path | None = None,
    certificates: Mapping[str, str] | None = None,
    uncertified: Mapping[str, str] | None = None,
    decision_validation: Mapping[str, Any] | None = None,
    start_steps: Mapping[str, Mapping[str, int]] | None = None,
    fallbacks: Mapping[str, Mapping[str, dict]] | None = None,
) -> WorkBatch:
    """The work items of ``methods`` on the tasks of ``release``, for this environment.

    Args:
        release: The Data Foundry release, as ``name@version``.
        methods: Registry names.
        policy: How budgets follow from a task.
        configs: Configs per method, counted from the default: one number for all, or one per method. ``None``
            takes every config of a method's list.
        datasets: The tasks to plan; every task of the release when ``None``.
        splits: The outer splits of a task to plan, as ``(repeat, fold)`` pairs; every split when ``None``.
        seed_replicates: 0 is the leaderboard; other values are seed studies.
        study: Changes to the methods' settings, the same for every item: a pipeline element name to the element
            that replaces the method's, to its reference, or to ``None`` for a stage switched off.
        pipelines: Per method, the elements the arena replaces in its settings, in the form of ``study``: the
            arena's own choice for the method, so a plan with them alone is no study. ``study`` goes on top.
        study_name: The name of the study the items belong to; empty for the leaderboard. A plan with ``study``, with
            ``test_sample`` or with a seed replicate other than 0 is a study and needs one: every item and its
            record state the name, and the results are stored under it, beside the leaderboard results of the method.
        test_sample: The test rows every item predicts and scores in place of the whole test side; the whole
            side when ``None``. The sample is of the plan, the same for every method. Not with a seed replicate
            other than 0.
        on_demand_above_s: Items with a longer fit budget are planned on machines that are not preempted.
        store: Where the release is read from; Data Foundry's default when ``None``.
        certificates: Per method, the key of the certificate it is planned under; every item of the method and
            its record state the key. An arena's plan fills it (``TabArenaV0pt2Context.plan``).
        uncertified: Per method planned without a certificate that holds, the reason; kept in the batch.
        decision_validation: Per model, the validation element its items get on a task where a decision threshold
            can change the error (:func:`tabarena.pipeline.threshold_can_change`) when its elements switch the
            validation off (``NoValidation``): a decision rule then has validated rows to be fitted on. ``None``
            for a method plans it as its elements say on every task.
        start_steps: Per method and dataset, the fallback step its items start at
            (:attr:`tabarena.method.MethodSettings.fallbacks`); 0, the method as it is, for any other.
        fallbacks: Per method and dataset, why its items start where they do, as the batch keeps it
            (:attr:`WorkBatch.fallbacks`).

    Returns:
        The batch, with the lock hash and the code sha of this environment.

    Raises:
        KeyError: A dataset is not in the release.
        ValueError: The plan is a study and has no name, the name cannot name a study, or the plan samples the
            test side under a seed replicate other than 0.
    """
    from data_foundry.release import get_release

    from tabarena.method import method_entry

    departs = [
        what
        for what, there in (
            ("a study override", bool(study)),
            ("a sample of the test side", test_sample is not None),
            ("a seed replicate other than 0", any(seed_replicates)),
        )
        if there
    ]
    if departs and not study_name:
        raise ValueError(
            f"A plan with {' and '.join(departs)} is a study: give it a study_name. Its results are stored under "
            "that name, beside the leaderboard results of the method and never in their place."
        )
    if study_name:
        check_study_name(study_name)
    if test_sample is not None and any(seed_replicates):
        raise ValueError(
            "A plan samples the test side or has a seed replicate other than 0, not both: the sample is drawn "
            "with the data seed, which another replicate changes."
        )
    sampled = None if test_sample is None else test_sample.to_dict()
    specs = {spec.name: spec for spec in get_release(release, store=store).tasks()}
    unknown = sorted(set(datasets or ()) - set(specs))
    if unknown:
        raise KeyError(f"{release} has no task {unknown}.")
    from tabarena.method.registry import fallback_steps

    for method, steps in (start_steps or {}).items():
        unknown_tasks = sorted(set(steps) - set(specs))
        if unknown_tasks:
            raise KeyError(f"{release} has no task {unknown_tasks}.")
        beyond = {name: step for name, step in steps.items() if not 0 <= step <= fallback_steps(method)}
        if beyond:
            raise ValueError(f"{method} states {fallback_steps(method)} fallback steps; asked to start at {beyond}.")
    items = []
    for method in methods:
        system = method_entry(method).kind == "system"
        starts = (start_steps or {}).get(method, {})
        stated = {**(pipelines or {}).get(method, {}), **(study or {})}
        held = None if system else (decision_validation or {}).get(method)
        for name in datasets or sorted(specs):
            spec = specs[name]
            changes = stored_study(stated)
            if held is not None and _without_validation(changes) and threshold_can_change(spec.info):
                changes = stored_study({**stated, "validation": held})
            budget = policy.budget(spec, system=system)
            preemptible = on_demand_above_s is None or budget.fit_s <= on_demand_above_s
            machine = policy.machine(spec)
            pairs = [(f.repeat, f.fold) for f in spec.split_facts] if splits is None else list(splits(spec))
            task = TaskRef(name=name, release=release)
            key = (certificates or {}).get(method, "")
            items += [
                WorkItem(
                    method,
                    config,
                    task,
                    repeat,
                    fold,
                    budget,
                    replicate,
                    preemptible,
                    changes,
                    certificate=key,
                    study_name=study_name,
                    machine=machine,
                    test_sample=sampled,
                    fallback=starts.get(name, 0),
                )
                for repeat, fold in pairs
                for config in range(_n_configs(method, configs))
                for replicate in seed_replicates
            ]
    return WorkBatch(
        items=tuple(items),
        release=release,
        lock_hash=lock_hash(),
        code_sha=code_sha(),
        uncertified=dict(uncertified or {}),
        fallbacks={method: dict(by) for method, by in (fallbacks or {}).items() if by},
    )
