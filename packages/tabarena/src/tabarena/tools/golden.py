"""Check or rewrite the goldens of the pinned arenas (:mod:`tabarena.contexts.golden`).

Usage, from the repository root:
    python -P -m tabarena.tools.golden --check                     # panel, subsets and task metadata, offline
    python -P -m tabarena.tools.golden leaderboards --check        # from the hosted results (about 150 MB)
    python -P -m tabarena.tools.golden splits --check --smallest 5 # a small sample of the task data
    python -P -m tabarena.tools.golden splits --check --arena tabarena --workers 8
    python -P -m tabarena.tools.golden leaderboards --refresh      # same methods, new numbers
    python -P -m tabarena.tools.golden leaderboards --refresh --repin-methods

``--check`` exits non-zero and lists every difference. ``--refresh`` rewrites the committed files
and prints what changed against the previous ones, which is the text to put into the pull request
that changes a golden on purpose. A refresh of the leaderboards keeps the pinned methods unless
``--repin-methods`` pins the arena's current roster.

``splits`` loads the task data, which is downloaded when it is not cached: about 1 GB for all of
TabArena-v0.1, and 11 GB plus 21 GB of converted tasks for all of BeyondArena. ``--datasets`` and
``--smallest`` restrict it.
"""

from __future__ import annotations

import argparse
import sys

from tabarena.contexts import golden

PARTS = ("leaderboards", "subsets", "splits")


def _datasets(arena: golden.GoldenArena, args: argparse.Namespace) -> list[str] | None:
    if args.datasets:
        return args.datasets
    return golden.smallest_datasets(arena, args.smallest) if args.smallest else None


def check(arena: golden.GoldenArena, parts: list[str], args: argparse.Namespace) -> list[str]:
    """The differences between the arena's goldens and what the code computes, for the given parts.

    No part means the offline ones: the panel leaderboard, the subsets, and the split tables against
    the committed task metadata.
    """
    problems = []
    if not parts or "leaderboards" in parts:
        problems += golden.check_panel(arena)
    if "leaderboards" in parts:
        problems += golden.check_leaderboards(arena)
    if not parts or "subsets" in parts:
        problems += golden.check_subsets(arena)
    if not parts or "splits" in parts:
        problems += golden.check_splits_against_metadata(arena)
    if "splits" in parts:
        problems += golden.check_splits(arena, datasets=_datasets(arena, args), workers=args.workers)
    return problems


def refresh(arena: golden.GoldenArena, parts: list[str], args: argparse.Namespace) -> list[str]:
    """Rewrite the given parts of the arena's goldens and return what changed."""
    changes = []
    if "leaderboards" in parts:
        changes += golden.refresh_leaderboards(arena, repin_methods=args.repin_methods)
    if "subsets" in parts:
        changes += golden.refresh_subsets(arena)
    if "splits" in parts:
        changes += golden.refresh_splits(arena, datasets=_datasets(arena, args), workers=args.workers)
    return changes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", help=f"which goldens: {', '.join(PARTS)} (default: the offline checks)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="compare the goldens with what the code computes")
    mode.add_argument("--refresh", action="store_true", help="rewrite the goldens and print what changed")
    parser.add_argument("--arena", nargs="+", choices=list(golden.GOLDEN_ARENAS), default=list(golden.GOLDEN_ARENAS))
    parser.add_argument("--repin-methods", action="store_true", help="leaderboards: pin the arena's current roster")
    parser.add_argument("--datasets", nargs="+", help="splits: only these datasets")
    parser.add_argument("--smallest", type=int, help="splits: only the N pinned datasets with the fewest rows")
    parser.add_argument("--workers", type=int, default=1, help="splits: processes that load and hash tasks")
    args = parser.parse_args(argv)
    unknown = sorted(set(args.parts) - set(PARTS))
    if unknown:
        parser.error(f"unknown parts {unknown}, choose from: {', '.join(PARTS)}")
    if args.refresh and not args.parts:
        parser.error(f"--refresh needs the parts to rewrite: {', '.join(PARTS)}")

    failed = False
    for key in args.arena:
        arena = golden.GOLDEN_ARENAS[key]
        lines = (refresh if args.refresh else check)(arena, args.parts, args)
        what = ", ".join(args.parts) or "offline checks"
        if args.refresh:
            print(f"{arena.name}: rewrote {what} in {arena.directory}, lines of changes: {len(lines)}")
        else:
            print(f"{arena.name}: {what}: {'ok' if not lines else f'lines of differences: {len(lines)}'}")
            failed = failed or bool(lines)
        for line in lines:
            print(f"  {line}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
