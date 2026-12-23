"""The knowledge skill states the v0.2 protocol as numbered rules: every id and every code pointer has to resolve."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SKILL = REPO / ".claude" / "skills" / "knowledge-tabarena"
REFERENCES = sorted((SKILL / "references").glob("*.md"))
BANNER = "This is only for TabArena-v0.2. TabArena-v0.1 and BeyondArena were run differently"
ROOTS = {"tabarena": REPO / "packages" / "tabarena" / "src", "tabflow": REPO / "packages" / "tabflow" / "src"}

RULE_ROW = re.compile(r"^\| (R-[A-Z]+-\d+) \| (.+?) \| (.+?) \|$", re.MULTILINE)
RULE_ID = re.compile(r"\bR-[A-Z]+-\d+\b")
POINTER = re.compile(r"^`([\w./-]+\.py)::(\w+)`$")


def _rules() -> list[tuple[str, str, str]]:
    """Every rule of the skill as ``(id, text, held by)``, from all of its files."""
    return [rule for path in sorted(SKILL.rglob("*.md")) for rule in RULE_ROW.findall(path.read_text())]


def _defined(path: Path) -> set[str]:
    """The names a module defines at its top level: functions, classes and assigned names."""
    names: set[str] = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _file(pointer: str) -> Path:
    root = pointer.split("/", 1)[0]
    return ROOTS[root] / pointer if root in ROOTS else REPO / pointer


def test_the_skill_has_rules():
    assert len(_rules()) >= 100


@pytest.mark.parametrize("name", ["README.md", "SKILL.md"])
def test_the_first_lines_say_which_arena_the_skill_is_for(name):
    text = (SKILL / name).read_text()
    body = text.split("---\n", 2)[2] if text.startswith("---\n") else text
    assert BANNER in "\n".join(body.strip().splitlines()[:4])


def test_the_index_names_every_reference_file():
    index = (SKILL / "SKILL.md").read_text().split("## Reference files", 1)[1]
    assert set(re.findall(r"\]\(references/(\w+\.md)\)", index)) == {path.name for path in REFERENCES}


@pytest.mark.parametrize("path", REFERENCES, ids=lambda path: path.name)
def test_the_index_lists_the_groups_of_a_reference_file(path):
    index = (SKILL / "SKILL.md").read_text().split("## Reference files", 1)[1]
    row = next(line for line in index.splitlines() if f"(references/{path.name})" in line)
    groups = {rule_id.rsplit("-", 1)[0] for rule_id, _, _ in RULE_ROW.findall(path.read_text())}
    assert set(re.findall(r"`(R-[A-Z]+)`", row)) == groups


def test_rule_ids_are_unique_and_counted_from_one_per_group():
    ids = [rule_id for rule_id, _, _ in _rules()]
    assert len(ids) == len(set(ids))
    groups: dict[str, list[int]] = {}
    for rule_id in ids:
        _, group, number = rule_id.split("-")
        groups.setdefault(group, []).append(int(number))
    for group, numbers in groups.items():
        assert sorted(numbers) == list(range(1, len(numbers) + 1)), (
            f"the rules of {group} are not numbered 1, 2, 3, ..."
        )


@pytest.mark.parametrize(("rule_id", "held_by"), [(rule_id, held_by) for rule_id, _, held_by in _rules()])
def test_a_rule_names_code_that_exists_or_says_planned(rule_id, held_by):
    if held_by == "planned":
        return
    pointer = POINTER.match(held_by)
    assert pointer, f"{rule_id}: 'Held by' is a pointer `path.py::name` or the word planned, not {held_by!r}"
    path, name = _file(pointer.group(1)), pointer.group(2)
    assert path.is_file(), f"{rule_id}: {pointer.group(1)} does not exist"
    assert name in _defined(path), f"{rule_id}: {pointer.group(1)} defines no {name}"


def test_every_cited_rule_id_is_a_rule():
    known = {rule_id for rule_id, _, _ in _rules()}
    texts = [REPO / "AGENTS.md", REPO / "CLAUDE.md", *sorted((REPO / ".claude" / "skills").rglob("*.md"))]
    texts += sorted((REPO / "packages").rglob("src/**/*.py"))
    unknown = {
        f"{path.relative_to(REPO)}: {rule_id}"
        for path in texts
        if path.is_file()
        for rule_id in RULE_ID.findall(path.read_text(errors="ignore"))
        if rule_id not in known
    }
    assert not unknown, f"cited rule ids that the knowledge skill does not define: {sorted(unknown)}"
