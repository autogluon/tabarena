"""The command line of :mod:`tabarena.tools.golden`."""

from __future__ import annotations

import pytest

from tabarena.contexts import golden
from tabarena.tools.golden import main


def test_check_without_parts_runs_the_offline_checks(capsys):
    assert main(["--check"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "TabArena-v0.1: offline checks: ok",
        "BeyondArena: offline checks: ok",
    ]


def test_check_lists_the_differences_and_fails(monkeypatch, capsys):
    monkeypatch.setattr(golden, "check_subsets", lambda arena: [f"{arena.name} subset differs"])

    assert main(["subsets", "--check", "--arena", "tabarena"]) == 1

    assert capsys.readouterr().out.splitlines() == [
        "TabArena-v0.1: subsets: lines of differences: 1",
        "  TabArena-v0.1 subset differs",
    ]


def test_refresh_prints_what_changed(monkeypatch, capsys):
    monkeypatch.setattr(golden, "refresh_subsets", lambda arena: [f"{arena.name} subset differs"])

    assert main(["subsets", "--refresh", "--arena", "beyondarena"]) == 0

    directory = golden.GOLDEN_ARENAS["beyondarena"].directory
    assert capsys.readouterr().out.splitlines() == [
        f"BeyondArena: rewrote subsets in {directory}, lines of changes: 1",
        "  BeyondArena subset differs",
    ]


@pytest.mark.parametrize("argv", [["--refresh"], ["leaderboard", "--check"], ["subsets"], ["--check", "--refresh"]])
def test_rejected_command_lines(argv, capsys):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2
    assert "usage:" in capsys.readouterr().err
