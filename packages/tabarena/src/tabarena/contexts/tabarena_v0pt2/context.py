"""The TabArena-v0.2 context: the tasks of a release, the arena's settings, and the plan of a run."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from tabarena.contexts.tabarena_v0pt2.arena.config import TabArenaV0pt2Alpha
from tabarena.contexts.tabarena_v0pt2.run_config import FEATURE_CACHE
from tabarena.contexts.tabarena_v0pt2.splits import SPLIT_SETS, SplitSet

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pandas as pd
    from data_foundry.task import TaskSpec

    from tabarena.certify import Certificate
    from tabarena.contexts.tabarena_v0pt2.evaluation import Evaluation, EvaluationSettings, MethodState
    from tabarena.contexts.tabarena_v0pt2.run_config import RunConfig
    from tabarena.run import BudgetPolicy, SampledTest, WorkBatch
    from tabarena.store import ResultStore

__all__ = ["FEATURE_CACHE", "CertificateError", "TabArenaV0pt2Context"]


class CertificateError(RuntimeError):
    """A method is planned without a certificate that holds for the installed code."""


def _earlier_records(results: ResultStore, method: str) -> pd.DataFrame | None:
    """The records of a method's earlier results; ``None``, with a warning, when the store has no upload of it.

    Raises:
        FileNotFoundError: The store is a folder without any upload of the arena, so it is not the store of the
            earlier results: a plan from it would start every dataset without the fallback step it is known to need.
    """
    try:
        return results.records(method)
    except KeyError:
        return None
    except FileNotFoundError:
        if results.local and not results.fs.exists(f"{results.root}/current/{results.arena}"):
            raise FileNotFoundError(f"{results.root} holds no results of {results.arena}.") from None
        warnings.warn(f"No earlier results of {method} in the store: its datasets start at step 0.", stacklevel=2)
        return None


class TabArenaV0pt2Context:
    """TabArena-v0.2 on one Data Foundry release.

    The release, budget policy, config counts, certify tiers and the pipeline elements a method runs with come
    from :attr:`config`, the leaderboard (:class:`~tabarena.contexts.tabarena_v0pt2.arena.config.TabArenaV0pt2Alpha`).
    A subclass that names another run config is the arena under it::

        class SmallArena(TabArenaV0pt2Context):
            config = SmallRun

    Args:
        release: The release, as ``name@version``; the config's when ``None``.
        store: Where the release is read from; Data Foundry's default when ``None``.
        policy: How budgets follow from a task; the config's when ``None``.
        n_configs: The configs of a method that every split runs, counted from the default: one number for all
            methods, or one per method. A method that a mapping does not name runs its default config. The
            config's roster when ``None``.
        split_sets: The split sets of the arena by name.
        certificates: The folder certificates are read from; certify's default when ``None``.
        certify_tiers: The tiers whose gates a method has to have passed to be planned; the config's when ``None``.
    """

    name = "TabArena-v0.2"
    config: type[RunConfig] = TabArenaV0pt2Alpha
    """The leaderboard the arena plans and evaluates (:mod:`tabarena.contexts.tabarena_v0pt2.arena.config`)."""

    def __init__(
        self,
        release: str | None = None,
        *,
        store: str | Path | None = None,
        policy: BudgetPolicy | None = None,
        n_configs: int | Mapping[str, int] | None = None,
        split_sets: Mapping[str, SplitSet] = SPLIT_SETS,
        certificates: str | Path | None = None,
        certify_tiers: Sequence[str] | None = None,
    ):
        config = self.config
        config.check()
        self.release, self.store = release or config.release, store
        self.policy = config.policy() if policy is None else policy
        self.n_configs = config.configs() if n_configs is None else n_configs
        self.split_sets = dict(split_sets)
        self.certificates = certificates
        self.certify_tiers = tuple(config.certify_tiers if certify_tiers is None else certify_tiers)
        self._specs: dict[str, TaskSpec] | None = None
        self._builds: dict[str, dict[str, str]] = {}

    def specs(self) -> dict[str, TaskSpec]:
        """The task spec of every dataset of the release, by name; read once, and no data file is fetched."""
        if self._specs is None:
            from data_foundry.release import get_release

            self._specs = {spec.name: spec for spec in get_release(self.release, store=self.store).tasks()}
        return self._specs

    def builds_of(self, release: str) -> dict[str, str]:
        """The fit key of every dataset of a release, by name: this release or another one; read once."""
        if release not in self._builds:
            from data_foundry.release import get_release

            manifest = get_release(release, store=self.store).manifest
            self._builds[release] = {entry.name: entry.fit_key for entry in manifest.datasets}
        return self._builds[release]

    def catalog(self, *, count_categories: bool = False) -> pd.DataFrame:
        """The datasets table of the release: one row per dataset with what a run sees of it, such as its problem
        type, the regime of its splits, the most rows a fit gets and the kinds of its features.

        Args:
            count_categories: Count the categories of a dataset whose task spec states none, which reads its
                data. A release built before the specs held the counts needs it for the ``high-cardinality``
                filter of the website.
        """
        from data_foundry.release import datasets_table, get_release

        return datasets_table(get_release(self.release, store=self.store), count_categories=count_categories)

    def split_set(self, splits: str | SplitSet | None = None) -> SplitSet:
        """A split set by name; the config's (:attr:`RunConfig.splits`) when ``None``.

        Raises:
            KeyError: The arena has no such split set.
        """
        if isinstance(splits, SplitSet):
            return splits
        splits = splits or self.config.splits
        if splits not in self.split_sets:
            raise KeyError(f"{self.name} has no split set {splits!r}; it has {sorted(self.split_sets)}.")
        return self.split_sets[splits]

    def tasks(self, splits: str | SplitSet | None = None, datasets: Sequence[str] | None = None) -> list[TaskSpec]:
        """The task specs of a split set, by name; ``datasets`` keeps only the named ones.

        Raises:
            KeyError: A named dataset is not in the splits.
        """
        chosen = self.split_set(splits)
        specs = {name: spec for name, spec in sorted(self.specs().items()) if chosen.tasks(spec)}
        if datasets is None:
            return list(specs.values())
        unknown = sorted(set(datasets) - set(specs))
        if unknown:
            raise KeyError(f"the splits {chosen.name!r} of {self.release} has no task {unknown}.")
        return [specs[name] for name in datasets]

    def configs_of(self, method: str, count: int | None = None) -> int:
        """The configs of ``method`` that a split runs: ``count``, or the arena's count when ``None``, and the
        whole list of a method whose list is shorter.
        """
        from tabarena.method import method_entry

        if count is None:
            count = self.n_configs if isinstance(self.n_configs, int) else self.n_configs.get(method, 1)
        entry = method_entry(method)
        return count if callable(entry.configs) else min(count, len(entry.configs))

    def of_study(self, name: str, *, n_configs: int | Mapping[str, int] | None = None) -> TabArenaV0pt2Context:
        """The arena as a study the arena names runs it: under the study's budget policy and config count.

        The results of a study are in no leaderboard of the arena. This context reads them as a leaderboard of
        their own, which is how the ``smoke`` study ends: ``context.of_study("smoke").evaluate(
        store.of_study("smoke"), methods, splits="lite")``. The seconds per 1,000 rows of such a leaderboard
        are stated against the rows of the arena's splits (:meth:`cells`), so those of a study that samples
        rows are too low by the share it leaves out.

        Args:
            name: A name of :data:`~tabarena.contexts.tabarena_v0pt2.studies.STUDY_PLANS`.
            n_configs: The config counts the study was planned with, when they are not the study's own.
        """
        from tabarena.contexts.tabarena_v0pt2.studies import STUDY_PLANS

        if name not in STUDY_PLANS:
            raise KeyError(f"{self.name} names no study {name!r}; it names {sorted(STUDY_PLANS)}.")
        found = STUDY_PLANS[name]
        counts = n_configs if n_configs is not None else found.configs
        return type(self)(
            self.release,
            store=self.store,
            policy=found.budget or self.policy,
            n_configs=self.n_configs if counts is None else counts,
            split_sets=self.split_sets,
            certificates=self.certificates,
            certify_tiers=self.certify_tiers,
        )

    def entries(
        self,
        store: ResultStore,
        method: str,
        *,
        splits: str | SplitSet | None = None,
        datasets: Sequence[str] | None = None,
        upload: str | None = None,
        workers: int = 1,
        seed_replicate: int = 0,
        ks: Sequence[int] | None = None,
        post: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """The leaderboard entries of a method from its stored records, one row per entry and outer split.

        A method with a config list has five entries: its default, tuned@K and tuned@T, and the ensembles of
        the two. K is the config count of the arena, and T is the fit budget a system gets on the task. A
        method with one config has its default entry only.

        A config-system (:attr:`MethodEntry.config_system`) has one entry: the ensemble of its first K configs,
        with the ``kind`` of a system. Its configs are a portfolio no model may search, so its default and its
        tuned config are no entries of the leaderboard.

        Args:
            store: The result store of the arena.
            method: The method.
            splits: A split set of the arena; the config's when ``None``.
            datasets: Datasets of the splits; all of them when ``None``.
            upload: An upload id; the live upload when ``None``.
            workers: The datasets whose entries are computed at one time, in threads. An ensembled entry calls
                the scorer of its task a thousand times on the validated rows of a split, which takes minutes
                on a split with a million rows, and that time is spent in numpy and scikit-learn, where threads
                run side by side. The errors of the entries do not depend on the number.
            seed_replicate: The seed replicate whose records make the entries: 0 on the leaderboard, another one in
                the store of a seed study.
            ks: The entries of a tuning trajectory in place of those of the leaderboard: the default, and tuned@k
                with its ensemble for the counts of ``ks`` below the count the method runs and for that count
                (:func:`tabarena.contexts.tabarena_v0pt2.tuning.trajectory_ks`). No entry is under the time
                budget. Every count mixes its own ensemble, so the time to compute the entries grows with
                the number of counts.
            post: The calibration and the decision rule applied to the stored predictions where a record's
                pipeline has none, by place (:class:`~tabarena.store.RecordSource`); the config's for the method
                when ``None`` (:meth:`RunConfig.post_hoc_of`), and ``{}`` reads the records as they are stored.

        Returns:
            The columns of :data:`tabarena.contexts.tabarena_v0pt2.tuning.COLUMNS`. Datasets without a record
            of the method have no row. A record counts when it is of the dataset build of the release, with
            scores under the release's scorer, stored or from a rescore (:func:`tabarena.store.for_release`).
        """
        import pandas as pd

        from tabarena.contexts.tabarena_v0pt2.tuning import COLUMNS, Tuner, arena_pipeline, trajectory_ks
        from tabarena.method import method_entry
        from tabarena.store import RecordSource

        planned, specs, entry = self.configs_of(method), self.specs(), method_entry(method)
        post = self.config.post_hoc_of(method) if post is None else post
        counts = [planned] if ks is None else trajectory_ks(planned, ks) or [planned]
        usual = entry.default_pipeline if entry.kind == "system" else arena_pipeline(self.config)
        how = {"kind": entry.leaderboard_kind, "default": usual}
        ran = set(store.records(method, upload=upload, governs=True, seed_replicate=seed_replicate).dataset)

        def of(spec: TaskSpec) -> list[pd.DataFrame]:
            source = RecordSource(
                store, method, upload=upload, specs=specs, release=self.release, post=post, dataset=spec.name
            )
            tuner = Tuner(source, specs, planned=planned, seed_replicate=seed_replicate, **how)
            found = [tuner.entries(k=k) for k in counts]
            found = [found[0], *(frame[frame.variant != "default"] for frame in found[1:])]
            if entry.config_system:
                return [frame[frame.variant == "tuned_ensemble"] for frame in found]
            if ks is None and planned > 1:
                by_time = tuner.entries(budget_s={spec.name: self.policy.budget(spec, system=True).fit_s})
                found.append(by_time[by_time.variant != "default"])
            return found

        tasks = [spec for spec in self.tasks(splits, datasets) if spec.name in ran]
        if workers > 1 and len(tasks) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers) as pool:
                per_task = list(pool.map(of, tasks))
        else:
            per_task = [of(spec) for spec in tasks]
        # a dataset whose records do not count has no row
        frames = [frame for found in per_task for frame in found if len(frame)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(COLUMNS))

    def planned(self, method: str, splits: str | SplitSet | None = None) -> pd.DataFrame:
        """The items a method runs on a split set: ``dataset``, ``repeat``, ``fold`` and ``config``."""
        import pandas as pd

        chosen, configs = self.split_set(splits), range(self.configs_of(method))
        rows = [
            {"dataset": spec.name, "repeat": repeat, "fold": fold, "config": config}
            for spec in self.tasks(chosen)
            for repeat, fold in chosen.pairs(spec)
            for config in configs
        ]
        return pd.DataFrame(rows, columns=["dataset", "repeat", "fold", "config"])

    def cells(self, splits: str | SplitSet | None = None) -> pd.DataFrame:
        """The outer splits of a split set: ``dataset``, ``repeat``, ``outer_fold``, and ``fold``, the position of
        the split among the splits of its task, which is the seed column of a leaderboard. ``n_train`` and
        ``n_test`` are the rows of the split that a fit gets by default and that are predicted: an evaluation
        states the seconds of an entry per 1,000 of them.
        """
        import pandas as pd

        from tabarena.contexts.tabarena_v0pt2.tuning import split_position

        chosen = self.split_set(splits)
        rows = []
        for spec in self.tasks(chosen):
            for repeat, fold in chosen.pairs(spec):
                facts = spec.split_address(repeat, fold)
                position = split_position(spec, repeat, fold)
                split = {"dataset": spec.name, "repeat": repeat, "outer_fold": fold, "fold": position}
                rows.append(split | {"n_train": facts.n_train, "n_test": facts.n_test})
        return pd.DataFrame(rows, columns=["dataset", "repeat", "outer_fold", "fold", "n_train", "n_test"])

    def state(
        self,
        store: ResultStore,
        method: str,
        *,
        splits: str | SplitSet | None = None,
        upload: str | None = None,
        seed_replicate: int = 0,
    ) -> MethodState:
        """Where a method stands against its plan on a split set: complete, complete with exclusions, or incomplete.

        A method that ran on another release is partial when the plan holds datasets that its release does not:
        :attr:`MethodState.lacks` names them, and they do not make it incomplete. The records of seed replicate
        0 are held against the plan; the store of a seed study holds other replicates.

        On the leaderboard, a finished record whose fit or predict clock is past the deadline of the arena's budget
        for its task is no record of its planned item (:attr:`MethodState.over_limit`). The store of a study
        is not held against the arena's budgets, because a study may run under its own.
        """
        from tabarena.contexts.tabarena_v0pt2.evaluation import method_state
        from tabarena.method import method_entry

        planned = self.planned(method, splits)
        system = method_entry(method).kind == "system"  # as a plan decides the budget of its items
        limits = {spec.name: self.policy.budget(spec, system=system) for spec in self.tasks(splits)}
        return method_state(
            store,
            method,
            planned,
            upload=upload,
            specs=self.specs(),
            builds_of=self.builds_of,
            seed_replicate=seed_replicate,
            limits=None if store.study else limits,
        )

    def study(
        self,
        store: ResultStore,
        name: str,
        methods: Sequence[str],
        *,
        splits: str | SplitSet | None = None,
        seed_replicates: Sequence[int] = (0,),
        workers: int = 1,
    ) -> pd.DataFrame:
        """The entries of some methods under a study, next to their leaderboard entries.

        A study is a plan that departs from the arena (:meth:`plan` with a ``study_name``). Its results are in
        no leaderboard. :func:`tabarena.contexts.tabarena_v0pt2.against_leaderboard` and
        :func:`~tabarena.contexts.tabarena_v0pt2.seed_spread` make the two tables of a study from the rows.

        Args:
            store: The result store of the arena.
            name: The name of the study.
            methods: The methods.
            splits: A split set of the arena, by name or as an object; the config's when ``None``.
            seed_replicates: The seed replicates of the study to read.
            workers: The datasets of a method whose entries are computed at one time (:meth:`entries`).

        Returns:
            :data:`~tabarena.contexts.tabarena_v0pt2.studies.STUDY_COLUMNS`: the entry columns, then ``study``
            (empty for the rows of the leaderboard) and ``seed_replicate``. A method without an upload on one side
            has no rows of that side.
        """
        from tabarena.contexts.tabarena_v0pt2.studies import study_entries

        return study_entries(
            self, store, name, methods, splits=splits, seed_replicates=seed_replicates, workers=workers
        )

    def evaluate(
        self,
        store: ResultStore,
        methods: Sequence[str],
        *,
        splits: str | SplitSet | None = None,
        settings: EvaluationSettings | None = None,
        workers: int = 1,
        ks: Sequence[int] | None = None,
    ) -> Evaluation:
        """The evaluation of some methods on a split set, from their stored records.

        A method with an untriaged failure, a fix that was not run again, or a planned item without a record is
        incomplete: it is in :attr:`Evaluation.states` and in no view. The entries of the other methods are
        imputed where they have no result, and :meth:`Evaluation.view` gives the headline, the common support
        and the eligible tasks. A method whose release does not hold some datasets of this one is partial: it
        is evaluated on the datasets it has, and :meth:`Evaluation.leaderboard` marks its rows.

        Args:
            store: The result store of the arena.
            methods: The methods.
            splits: A split set of the arena; the config's when ``None``.
            settings: The reference entries and the thresholds; the config's (:meth:`RunConfig.evaluation`) when ``None``.
            workers: The datasets of a method whose entries are computed at one time (:meth:`entries`).
            ks: Evaluate the tuning trajectories in place of the leaderboard: the entries of every method over these
                config counts (:meth:`entries`), such as
                :data:`~tabarena.contexts.tabarena_v0pt2.tuning.TRAJECTORY_KS`. :meth:`write_website_grid`
                takes such an evaluation as ``trajectories`` and writes the trajectory pages of it. Its
                entries are no website table: a method has tuned entries of several counts.
        """
        import pandas as pd

        from tabarena.contexts.tabarena_v0pt2.evaluation import evaluate, first_apart, scored_other_rows
        from tabarena.contexts.tabarena_v0pt2.tuning import COLUMNS

        states = {method: self.state(store, method, splits=splits) for method in methods}
        cells = self.cells(splits)
        evaluated = [method for method, state in states.items() if state.state != "incomplete"]
        apart = scored_other_rows(store, evaluated, datasets=set(cells.dataset))
        if apart:
            raise ValueError("The methods of an evaluation are scored on the same test rows:\n  " + first_apart(apart))
        self._check_references(store, evaluated, set(cells.dataset), tuning=ks is not None)
        frames = [
            self.entries(store, method, splits=splits, workers=workers, ks=ks)
            for method, state in states.items()
            if state.state != "incomplete"
        ]
        entries = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(COLUMNS))
        at = pd.MultiIndex.from_frame(entries[["dataset", "fold"]])
        entries = entries[at.isin(pd.MultiIndex.from_frame(cells[["dataset", "fold"]]))]
        return evaluate(entries, states, cells, settings or self.config.evaluation())

    def _check_references(
        self, store: ResultStore, methods: Sequence[str], datasets: set[str], *, tuning: bool
    ) -> None:
        """Fail before any entry is computed when the store lacks a reference file that a tuned entry reads.

        A default entry is the score its record states. The tuned and ensembled entries of a method with more
        than one config, and every tuning trajectory, score the predictions of several configs against the
        labels of the split, which the reference files hold.

        Raises:
            FileNotFoundError: The store does not hold the reference file of a split such an entry scores.
        """
        import pandas as pd

        splits = set()
        for method in methods:
            if not tuning and self.configs_of(method) < 2:
                continue
            frame = store.records(method, governs=True, status="ok")
            frame = frame[frame.dataset.isin(datasets)]
            splits |= {
                (
                    self.release if pd.isna(r.release) else str(r.release),
                    r.dataset,
                    r.fit_key,
                    int(r.repeat),
                    int(r.fold),
                )
                for r in frame.itertuples(index=False)
            }
        missing = store.missing_references(splits)
        if missing:
            raise FileNotFoundError(
                f"The store holds no reference file for {len(missing):,} of the {len(splits):,} splits the tuned "
                f"entries score, the first {missing[0]}. An upload writes the ones of its splits; for results "
                "uploaded without them, write them with tabarena.store.write_references(<release>, <folder>) into "
                "a folder store, or upload them to a bucket with tabarena.store.r2.upload_references."
            )

    def website_leaderboard(
        self, store: ResultStore, evaluation: Evaluation, view: str = "headline", **options: Any
    ) -> pd.DataFrame:
        """The leaderboard of a view as the table the leaderboard Space reads.

        The descriptor facts of a method come from its registry entry, and whether its data was checked
        from the pointer of its upload in ``store``. The table is of one tuning view, the one over the configs
        of a method unless ``tuning`` names the other: the default, the tuned and the ensembled entry of every
        method.

        Args:
            store: The result store the evaluation was read from.
            evaluation: The evaluation (:meth:`evaluate`).
            view: The view.
            **options: Passed to :func:`tabarena.contexts.tabarena_v0pt2.website.leaderboard.website_leaderboard`.
        """
        from tabarena.contexts.tabarena_v0pt2.website.leaderboard import website_leaderboard

        evaluated = [name for name, state in evaluation.states.items() if state.state != "incomplete"]
        data_checked = {name: store.data_checked(name) for name in evaluated}
        options.setdefault("tuning", "configs")
        return website_leaderboard(evaluation, view, data_checked=data_checked, **options)

    def dataset_facts(self) -> pd.DataFrame:
        """The facts of the release's datasets that the dataset subsets of the config read: one row per dataset
        (:func:`tabarena.contexts.tabarena_v0pt2.dataset_subsets.dataset_facts`).

        Raises:
            SubsetError: The committed facts are of another release.
        """
        from tabarena.contexts.tabarena_v0pt2.dataset_subsets import dataset_facts

        return dataset_facts(release=self.release)

    def subset_leaderboards(
        self,
        evaluation: Evaluation,
        *,
        keys: Sequence[str] | None = None,
        facts: pd.DataFrame | None = None,
        view: str = "headline",
        workers: int = 1,
        **options: Any,
    ) -> pd.DataFrame:
        """The leaderboard of an evaluation on each dataset subset of the config, in one table. Each subset has
        an Elo of its own, anchored at the reference entry like the leaderboard of all datasets.

        Args:
            evaluation: The evaluation (:meth:`evaluate`).
            keys: The subsets, by key; those with enough evaluated datasets to be official when ``None``.
            facts: The facts of the datasets; the committed ones of the release when ``None``.
            view: The view.
            workers: The processes that compute leaderboards side by side.
            **options: Passed to :meth:`~tabarena.contexts.tabarena_v0pt2.evaluation.Evaluation.leaderboard`.

        Returns:
            One row per subset and entry, the rows of all evaluated datasets first under the subset ``all``.
        """
        from tabarena.contexts.tabarena_v0pt2.dataset_subsets import subset_leaderboards

        facts = self.dataset_facts() if facts is None else facts
        catalog = self.config.dataset_subsets
        return subset_leaderboards(evaluation, catalog, facts, keys=keys, view=view, workers=workers, **options)

    def write_website_grid(
        self,
        store: ResultStore,
        evaluation: Evaluation,
        folder: str | Path,
        view: str = "headline",
        *,
        count_categories: bool = False,
        **options: Any,
    ) -> dict[Path, int]:
        """Write the leaderboard of every entrant pool and every dataset filter of the website into ``folder``.

        The datasets of a filter come from the catalog of the release, and whether the data was checked from
        the pointers in ``store``, as for :meth:`website_leaderboard`. The tables are of the tuning view over
        the configs of a method unless ``tuning`` names the other, and the pages the Space embeds are written
        next to them into ``pages.sqlite``. The trajectory pages are written with ``trajectories``, the
        evaluation of the same methods over config counts (:meth:`evaluate` with ``ks``).

        Args:
            store: The result store the evaluation was read from.
            evaluation: The evaluation (:meth:`evaluate`).
            folder: The folder to write into.
            view: The view of every table.
            count_categories: Count the categories of a dataset whose task spec states none (:meth:`catalog`).
            **options: Passed to :func:`tabarena.contexts.tabarena_v0pt2.website.leaderboard.write_website_grid`.

        Returns:
            The number of datasets of every table written, by its folder relative to ``folder``.
        """
        from tabarena.contexts.tabarena_v0pt2.website.leaderboard import write_website_grid

        evaluated = [name for name, state in evaluation.states.items() if state.state != "incomplete"]
        data_checked = {name: store.data_checked(name) for name in evaluated}
        options.setdefault("tuning", "configs")
        catalog = self.catalog(count_categories=count_categories)
        return write_website_grid(evaluation, catalog, folder, view, data_checked=data_checked, **options)

    def certificate(self, method: str) -> Certificate | None:
        """The certificate a plan schedules ``method`` under: the newest one that holds for the installed code
        and has passed the gates of the arena's tiers, the contamination gate on the arena's release.
        """
        from tabarena.certify import valid_certificate

        return valid_certificate(method, self.certificates, tiers=self.certify_tiers, release=self.release)

    def _uncovered_features(self, method: str, study: Mapping[str, Any] | None) -> str:
        """Why the certificates of ``method`` do not cover the feature steps ``study`` replaces, as one clause;
        empty when they do, or when it replaces none.

        Feature steps decide what a model reads of a row and of its group, so the method's own certificate says
        nothing about others. One made with these steps does, when its ``respects_groups`` passed.
        """
        from tabarena.certify.certificate import why_not_covered
        from tabarena.run.plan import stored_study

        if (study or {}).get("features") is None:
            return ""
        return why_not_covered(method, stored_study(study), self.certificates)

    def plan_study(
        self,
        name: str,
        methods: Sequence[str],
        *,
        splits: str | SplitSet | None = None,
        datasets: Sequence[str] | None = None,
        **options,
    ) -> WorkBatch:
        """The work items of ``methods`` under a study the arena names.

        Args:
            name: A name of :data:`~tabarena.contexts.tabarena_v0pt2.studies.STUDY_PLANS`.
            methods: Registry names.
            splits: A split set of the arena, by name or as an object; the study's own, or the config's, when ``None``.
            datasets: The tasks of the splits to consider; all of them when ``None``.
            **options: Passed on to :meth:`plan`, which names them. Without ``budget``, ``configs`` and
                ``test_sample`` the plan has the study's own.

        Returns:
            The batch of the study's change on the tasks it runs on. The same methods on the same tasks under
            :meth:`plan` are its leaderboard side.

        Raises:
            KeyError: The arena names no such study.
            ValueError: The study runs on none of the tasks.
        """
        from tabarena.contexts.tabarena_v0pt2.studies import STUDY_PLANS

        if name not in STUDY_PLANS:
            raise KeyError(f"{self.name} names no study {name!r}; it names {sorted(STUDY_PLANS)}.")
        found = STUDY_PLANS[name]
        splits = splits if splits is not None else found.splits
        names = [spec.name for spec in self.tasks(splits, datasets) if found.on(spec)]
        if not names:
            raise ValueError(f"The study {name!r} runs on no task of {self.release}: its change changes nothing there.")
        if options.get("budget") is None:
            options["budget"] = found.budget
        if options.get("configs") is None:
            options["configs"] = found.configs
        if options.get("test_sample") is None:
            options["test_sample"] = found.test_sample
        return self.plan(methods, splits=splits, datasets=names, study=found.study, study_name=name, **options)

    def plan(
        self,
        methods: Sequence[str],
        *,
        splits: str | SplitSet | None = None,
        datasets: Sequence[str] | None = None,
        budget: BudgetPolicy | None = None,
        configs: int | Mapping[str, int] | None = None,
        seed_replicates: Sequence[int] = (0,),
        study: dict | None = None,
        study_name: str = "",
        test_sample: SampledTest | None = None,
        on_demand_above_s: float | None = None,
        uncertified: str | None = None,
        decision_validation: Mapping[str, Any] | None = None,
        results: ResultStore | None = None,
        start_steps: Mapping[str, Mapping[str, int]] | None = None,
        start_reason: str | None = None,
    ) -> WorkBatch:
        """The work items of ``methods`` on a split set of the release.

        Args:
            methods: Registry names.
            splits: A split set of the arena, by name or as an object; the config's when ``None``.
            datasets: The tasks of the splits to plan; all of them when ``None``.
            budget: Another budget policy than the arena's. Such a plan is a study.
            configs: Configs per method, counted from the default: one number for all, or one per method. The
                arena's count when ``None``. A method with a shorter list of configs runs its whole list.
            seed_replicates: 0 is the leaderboard's; other values are seed studies.
            study: Changes to the methods' settings, the same for every item, on top of the pipeline elements
                the config replaces for each method (:meth:`RunConfig.method_pipeline`), which every item runs
                with.
            study_name: The name of the study. A plan with ``study``, with ``test_sample``, with another
                ``budget`` than the arena's or with a seed replicate other than 0 is a study and needs one. Its
                results are stored under the name, beside the leaderboard's results of the methods, and :meth:`study`
                reads them.
            test_sample: The test rows every item predicts and scores in place of the whole test side.
            on_demand_above_s: Items with a longer fit budget are planned on machines that are not preempted.
            uncertified: The reason to plan methods that have no certificate that holds. The batch records the
                reason per method, and the records of such a method state no certificate.
            decision_validation: Per method, the validation its items get on a task where a decision threshold
                can change the error when it runs without one elsewhere; the config's for a method it does not
                name (:meth:`RunConfig.method_decision_validation`).
            results: The store of the methods' earlier results. A dataset where an earlier run of a method passed
                at a fallback step starts at that step (:func:`tabarena.run.fallback_carry.carried_steps`); every
                dataset starts at 0 when ``None``. The batch states each carried step and its evidence.
            start_steps: Per method and dataset, a start step a person picked: lower than the carried one when the
                method is now faster, or for a step the method's steps no longer hold. Needs ``start_reason``.
            start_reason: Why a person picked ``start_steps``; the batch keeps it with each such step.

        Raises:
            CertificateError: A method has no certificate that holds, or none made with the feature steps the
                study replaces, and no reason was given.
            UnmappedFallbackError: An earlier run needed a step the method no longer holds, and no start was picked.
            ValueError: The plan is a study and has no name, or ``start_steps`` come without a reason.
        """
        from tabarena.certify import why_no_certificate
        from tabarena.run import plan

        self.config.check_values()
        if budget is not None and budget != self.policy and not study_name:
            raise ValueError(
                "A plan under another budget policy than the arena's is a study: give it a study_name. Its "
                "results are stored under that name, beside the leaderboard's results of the method."
            )
        chosen = self.split_set(splits)
        names = [spec.name for spec in self.tasks(chosen, datasets)]
        keys, without = {}, {}
        for method in methods:
            certificate, uncovered = self.certificate(method), self._uncovered_features(method, study)
            if certificate is not None and not uncovered:
                keys[method] = certificate.key
            elif uncovered:
                without[method] = uncovered
            else:
                without[method] = why_no_certificate(
                    method, self.certificates, tiers=self.certify_tiers, release=self.release
                )
        if without and not (uncertified or "").strip():  # an empty reason is none
            lines = "\n".join(f"  {method}: {why}." for method, why in without.items())
            raise CertificateError(
                f"{len(without)} of {len(methods)} methods cannot be planned:\n{lines}\n"
                "Run `python -P -m tabarena.certify <method>`, or for an entrant with other feature steps `python -P "
                "-m tabarena.contexts.tabarena_v0pt2.ledger certify <entrant>`, or pass uncertified=<reason> to plan "
                "them anyway."
            )
        steps, why = self._start_steps(methods, names, results, start_steps, start_reason)
        asked = configs if isinstance(configs, Mapping) else dict.fromkeys(methods, configs)
        counts = {method: self.configs_of(method, asked.get(method)) for method in methods}
        return plan(
            self.release,
            list(methods),
            policy=budget or self.policy,
            configs=counts,
            datasets=names,
            splits=chosen.pairs,
            seed_replicates=seed_replicates,
            study=study,
            pipelines={method: self.config.method_pipeline(method) for method in methods},
            decision_validation={
                method: (decision_validation or {}).get(method, self.config.method_decision_validation(method))
                for method in methods
            },
            study_name=study_name,
            test_sample=test_sample,
            on_demand_above_s=on_demand_above_s,
            store=self.store,
            certificates=keys,
            uncertified={method: f"{uncertified} ({why})" for method, why in without.items()},
            start_steps=steps,
            fallbacks=why,
        )

    @staticmethod
    def _start_steps(
        methods: Sequence[str],
        datasets: Sequence[str],
        results: ResultStore | None,
        picked: Mapping[str, Mapping[str, int]] | None,
        reason: str | None,
    ) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, dict]]]:
        """Per method and dataset, the fallback step its items start at and why: carried from ``results``, or
        picked by a person.
        """
        from tabarena.method import method_entry
        from tabarena.run.fallback_carry import carried_steps

        if picked and not (reason or "").strip():
            raise ValueError(
                "start_steps are a person's call (the method is now faster, or its steps changed): give the "
                "reason with start_reason, which the batch keeps with each step."
            )
        steps: dict[str, dict[str, int]] = {}
        why: dict[str, dict[str, dict]] = {}
        wanted = set(datasets)
        for method in methods:
            if method_entry(method).kind == "system":
                continue
            own = dict((picked or {}).get(method, {}))
            carried = {}
            if results is not None:
                records = _earlier_records(results, method)
                if records is not None:
                    records = records[records["dataset"].isin(wanted)]
                    carried = carried_steps(records, method, decided=own)
            for dataset, step in carried.items():
                if dataset not in own:
                    steps.setdefault(method, {})[dataset] = step.step
                    why.setdefault(method, {})[dataset] = step.to_dict()
            for dataset, step in own.items():
                steps.setdefault(method, {})[dataset] = int(step)
                before = carried.get(dataset)
                why.setdefault(method, {})[dataset] = {
                    "dataset": dataset,
                    "step": int(step),
                    "source": "picked",
                    "reason": reason,
                    "carried": None if before is None else before.step,
                }
        return steps, why
