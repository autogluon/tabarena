"""The process of one work item: ``python -m tabflow.item <spec file>`` stages the item and runs it.

The spec file is JSON with the item, the run mirror, the local folder for the results and a scratch folder.
The exit code tells the launcher what happened when there is no record: 75 means staging failed.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import traceback
from pathlib import Path

EXIT_OK, EXIT_FAILED, EXIT_STAGE = 0, 3, 75
"""Ran and wrote an ``ok`` record; ran and wrote a ``failed`` record; could not stage the item's task."""


def main(argv: list[str] | None = None) -> int:
    """Stage and run the item of a spec file; the record is in the item's folder below the spec's ``out``."""
    from tabarena.run import RunEnv, WorkItem, run_item, stage

    argv = sys.argv[1:] if argv is None else argv
    spec = json.loads(Path(argv[0]).read_text())
    item = WorkItem.from_dict(spec["item"])
    try:
        if spec.get("mirror") is None:
            env = RunEnv(out=Path(spec["out"]))
        else:
            env = stage(item, spec["mirror"], spec.get("stage_to"), out=spec["out"])
    except Exception:
        traceback.print_exc()
        return EXIT_STAGE
    record = run_item(item, env=dataclasses.replace(env, scratch=Path(spec["scratch"])))
    return EXIT_OK if record.status == "ok" else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
