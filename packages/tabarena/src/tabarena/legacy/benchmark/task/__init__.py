from __future__ import annotations

from tabarena.legacy.benchmark.task.in_memory import InMemoryTaskWrapper
from tabarena.legacy.benchmark.task.spec import (
    TaskSpec,
    register_task_spec_parser,
    task_spec_from_task_id_str,
)
from tabarena.legacy.benchmark.task.user_task import (
    UserTask,
    from_sklearn_splits_to_user_task_splits,
)
from tabarena.legacy.benchmark.task.wrapper import TaskWrapper

__all__ = [
    "InMemoryTaskWrapper",
    "TaskSpec",
    "TaskWrapper",
    "UserTask",
    "from_sklearn_splits_to_user_task_splits",
    "register_task_spec_parser",
    "task_spec_from_task_id_str",
]
