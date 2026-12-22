"""Work items: what a worker is handed, as plain data.

A :class:`WorkBatch` is a JSON-lines file. Its first line is the header (release, environment, code), and
every other line is one :class:`WorkItem`.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_foundry.task import TaskRef

from tabarena.run.budget import DEFAULT_MACHINE, Budget

BATCH_SCHEMA = 1
STUDY_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
"""What can name a study: one segment of a key of the results bucket."""


def check_study_name(name: str) -> str:
    """``name``, when it can name a study.

    Raises:
        ValueError: The name is not made of lower-case letters, digits, dots, hyphens and underscores, does not
            start with a letter or a digit, or has more than 64 characters.
    """
    if not STUDY_NAME.fullmatch(name):
        raise ValueError(
            f"{name!r} cannot name a study: a name is lower-case letters, digits, dots, hyphens and underscores, "
            "starts with a letter or a digit, and has 64 characters at most."
        )
    return name


@dataclass(frozen=True)
class WorkItem:
    """One model config or system on one outer split of one task."""

    method: str
    """The registry name."""
    config: int
    """The position in the method's ordered config list; 0 is the default."""
    task: TaskRef
    repeat: int
    fold: int
    budget: Budget
    seed_replicate: int = 0
    """0 on the leaderboard; other values are seed studies."""
    preemptible: bool = True
    """False for an item too long to finish between preemptions."""
    study: dict | None = None
    """The ablation override as stored: an element name to its reference, or to ``None`` for a stage switched off."""
    attempt: int = 0
    certificate: str = ""
    """The key of the certificate the method was planned under; empty for a method planned without one."""
    study_name: str = ""
    """The study the item belongs to; empty for an item of the leaderboard. A study's results go under its name."""
    machine: str = DEFAULT_MACHINE
    """The machine tier the item is planned for (:data:`tabarena.run.budget.MACHINES`): workers of that tier
    take it. The tier follows from the size of the task, so every method runs a task on the same tier."""
    test_sample: dict | None = None
    """The test rows a study's item predicts and scores, as :meth:`tabarena.run.SampledTest.to_dict` gives them;
    ``None`` for the whole test side, which is what the leaderboard predicts."""
    fallback: int = 0
    """The fallback step of the method the attempt runs (:attr:`tabarena.method.MethodSettings.fallbacks`): 0 for the
    method as it is, which every item runs first."""

    def __post_init__(self) -> None:
        """A study name can be a segment of a key, and a sample of the test side is of a study and its first seeds."""
        if self.study_name:
            check_study_name(self.study_name)
        if self.test_sample is not None and not self.study_name:
            raise ValueError(
                "An item with a sample of the test side belongs to a study: the leaderboard predicts every test row."
            )
        if self.test_sample is not None and self.seed_replicate:
            raise ValueError(
                "An item with a sample of the test side is of seed replicate 0: the sample is drawn with the data "
                "seed, which another replicate changes, and the configs of a split predict the same rows."
            )

    @property
    def key(self) -> str:
        """The item's path below a method's results: dataset, split, config, replicate and attempt."""
        replicate = f"_s{self.seed_replicate}" if self.seed_replicate else ""
        return f"{self.task.name}/r{self.repeat}_f{self.fold}/c{self.config}{replicate}/a{self.attempt}"

    def to_dict(self) -> dict[str, Any]:
        """The item as one JSON object."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkItem:
        """The item of :meth:`to_dict`."""
        return cls(**{**data, "task": TaskRef(**data["task"]), "budget": Budget(**data["budget"])})

    def retry(self) -> WorkItem:
        """The same item as its next attempt."""
        return dataclasses.replace(self, attempt=self.attempt + 1)

    def fall_back(self) -> WorkItem:
        """The same item as its next attempt, at the method's next fallback step."""
        return dataclasses.replace(self, attempt=self.attempt + 1, fallback=self.fallback + 1)


@dataclass(frozen=True)
class WorkBatch:
    """The items of one run, and the environment every worker must run them in."""

    items: tuple[WorkItem, ...]
    release: str
    lock_hash: str
    """The hash of the lock file of the environment."""
    code_sha: str
    uncertified: dict[str, str] = dataclasses.field(default_factory=dict)
    """Per method that was planned without a certificate that holds: the reason given for planning it anyway."""
    fallbacks: dict[str, dict[str, dict]] = dataclasses.field(default_factory=dict)
    """Per method and dataset whose items start at a fallback step other than 0, or at 0 by a person's call: the
    step and why (:mod:`tabarena.run.fallback_carry`), so a run states which fallback steps it planned."""

    def __post_init__(self) -> None:
        """Items are a tuple, and no item is named twice."""
        object.__setattr__(self, "items", tuple(self.items))
        keys = [(item.method, item.key) for item in self.items]
        if len(set(keys)) != len(keys):
            twice = sorted({k for k in keys if keys.count(k) > 1})[:3]
            raise ValueError(f"A batch names an item once; twice here: {twice}.")

    def save(self, path: str | Path) -> None:
        """Write the batch as JSON lines."""
        header = {
            "schema": BATCH_SCHEMA,
            "release": self.release,
            "lock_hash": self.lock_hash,
            "code_sha": self.code_sha,
            "uncertified": self.uncertified,
            "fallbacks": self.fallbacks,
        }
        lines = [json.dumps(header), *(json.dumps(item.to_dict(), sort_keys=True) for item in self.items)]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(lines) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> WorkBatch:
        """Read a batch written by :meth:`save`."""
        lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
        header = json.loads(lines[0])
        if header.pop("schema", None) != BATCH_SCHEMA:
            raise ValueError(f"{path} is no work batch of schema {BATCH_SCHEMA}.")
        return cls(items=tuple(WorkItem.from_dict(json.loads(line)) for line in lines[1:]), **header)

    def explain(self) -> str:
        """Per item: the resolved elements of its pipeline, the largest single fit, and the limits it runs under."""
        from tabarena.method import explain_item

        return "\n".join(explain_item(item) for item in self.items)
