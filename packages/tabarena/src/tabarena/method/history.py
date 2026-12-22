"""The settings of a method, frozen per version.

A model or system class states the settings of its method as they are now, and a record stores the settings its
run resolved. The code alone therefore loses what a method was before a change. A history per method keeps
it, in the ``frozen.json`` of the model or system folder that registers the method (one file for every method of the
folder, by name): one entry per version with what the method declares about its computation (:data:`COMPUTATION`), the
pipeline elements, the default config and a hash of the config list the version was frozen with. The last entry
is the current version, which every record of the method states. A declaration that differs from the last entry
is a new version that nobody froze yet (:func:`stale`), and the test of the histories fails on it as a lock file
fails on a changed dependency.

The history sees what a method declares, not its code. A fix in a wrapper or a new pin of its package changes
what the method computes without changing a declaration, so such a change is frozen as a version by hand
(``--code-change``).

```text
python -P -m tabarena.method.history check
python -P -m tabarena.method.history freeze LightGBM --note "text step: 64 components"
python -P -m tabarena.method.history freeze LightGBM --code-change --note "wrapper: categories keep their order"
python -P -m tabarena.method.history freeze --before-release
```

Versions count from the first release of an arena's results. Until then a history has one entry at version 1, and
a change is written into that entry (``--before-release``) with no new version.

A history is kept once per method, under its name in TabArena's registries. A run may call a model by its display
name (``Linear`` for ``LinearModel``) and calls a system by the name of its config generator (``AutoGluon`` for
``AutoGluon_16_extreme``); every such name reads the one history (:func:`registry_name`).

A method outside TabArena's registries keeps its history in a folder of its own (``--folder``) and states the
current version on its class (``MethodSettings.version``), which its records then state.

A method changes in one of two ways. In place: the class changes and a new version is frozen, so one method
stays on the leaderboard and its old settings stay readable here. Or as a new method: a new class, as a rule a subclass
of the old one, under a registry name of its own, so both stay runnable and both keep their results. The new
method's history starts at version 1 and states where it comes from (``freeze <New> --derived-from <Old>``):
the old method and the version it had then, which :func:`lineage` follows back over renames.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import enum
import functools
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Any

HISTORY_FILE = "frozen.json"
"""The file of a model or system folder that holds the histories of the methods the folder registers, by name."""
FOLDER = Path(__file__).parent / "frozen"
"""Where the history of a method that no folder of TabArena's registries registers is kept: ``<method>.json``."""
COMPUTATION = (
    "problem_types",
    "max_rows",
    "max_features",
    "max_cells",
    "max_classes",
    "seed_param",
    "seed_per_child",
    "refit_folds",
    "can_refit_full",
    "uses_sample_weight",
    "fit_metric",
    "fits_at_predict",
    "remote",
    "weights",
    "state_growth",
    "fallbacks",
)
"""The settings that say what a method computes, next to its pipeline: a version freezes these."""
OPERATIONAL = (
    "name",
    "key",
    "version",
    "priority",
    "gpus",
    "min_gpus",
    "physical_cores_only",
    "parallel_folds",
    "parallel_folds_min_rows",
    "warmup_modules",
    "cheap_hyperparameters",
    "fork_certified",
    "concurrency",
    "needs_validation",
)
"""Settings that name the method or say how a run is carried out: a version does not freeze them. Several are
facts AutoGluon states about a model class, which move with AutoGluon and change no result. ``needs_validation``
only refuses a pipeline without validation."""
CONFIGS = 25
"""The configs from the default on whose hash a version freezes: as many as an arena runs per method."""
VERSION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
"""What can name a version: it names the worklists of the method's failures, which are files."""


@dataclass(frozen=True)
class Version:
    """One version of a method: what it was frozen with."""

    version: str
    frozen_on: str
    note: str
    """What changed against the version before."""
    fingerprint: str
    """A hash of ``frozen``: an entry that was edited after it was written no longer matches it."""
    frozen: dict
    environment: dict = field(default_factory=dict)
    """The packages the entry was frozen under, by version. No part of the version: it says where to look when
    settings that are read from a package differ from the entry."""

    @property
    def pipeline(self) -> dict[str, dict]:
        """The pipeline elements of the version, each as its reference: what a study takes as its override."""
        return dict(self.frozen["pipeline"])


@dataclass(frozen=True)
class Origin:
    """The method another one was made from, and the version it had when the new one was first frozen."""

    method: str
    version: str


def _plain(value: Any) -> Any:
    """``value`` as JSON data that reads the same in every process."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_plain(item) for item in value]
        return sorted(items, key=json.dumps) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, float) and not math.isfinite(value):
        plain = repr(value)  # NaN equals nothing, itself included, and JSON has no word for it
    elif value is None or isinstance(value, (bool, int, float, str)):
        plain = value
    elif isinstance(value, enum.Enum):
        plain = _plain(value.value)
    elif isinstance(value, PurePath):
        plain = value.as_posix()
    elif isinstance(value, functools.partial):
        plain = {"partial": _plain(value.func), "args": _plain(value.args), "keywords": _plain(value.keywords)}
    elif type(value).__module__ == "numpy" and hasattr(value, "tolist"):  # a scalar or an array, without the import
        plain = _plain(value.tolist())
    elif isinstance(value, type) or callable(value):
        plain = f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', type(value).__qualname__)}"
    else:
        raise TypeError(
            f"{type(value).__module__}.{type(value).__qualname__} cannot be frozen: a version holds numbers, "
            "texts, containers of them, dataclasses, classes and functions."
        )
    return plain


CONFIG_DIGITS = 12
"""The significant digits of a float in the hash of the config list. A search space samples on a log scale with
numpy's ``exp`` and ``log``, whose last bits differ between a CPU with AVX-512 and one without; 12 digits hash the
same config list to the same value on both."""


def _rounded(value: Any) -> Any:
    """``value`` (plain JSON data) with every finite float at :data:`CONFIG_DIGITS` significant digits."""
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.{CONFIG_DIGITS}g}")
    return value


def _config_list(entry: Any) -> dict:
    """How many of the first ``CONFIGS`` configs the method has, and a hash of them (floats rounded)."""
    configs = []
    for position in range(CONFIGS):
        try:
            configs.append(_rounded(_plain(entry.config(position))))
        except IndexError:
            break
    return {"count": len(configs), "sha256": hashlib.sha256(json.dumps(configs, sort_keys=True).encode()).hexdigest()}


def registry_name(name: str) -> str:
    """The name in TabArena's registries of the method that a run builds by ``name``.

    The run path decides. A method someone registered by that name (``register_method``) is none of the
    registries and keeps its name. Otherwise it is the first model whose registry name or display name is
    ``name``, as ``get_model_info_from_name`` finds it for the run, and then the system whose config generator
    has that name. Two registry entries that one name builds (a model and its GPU entry with the same display
    name) therefore share the history of the entry the run finds. Any other name is returned as it is: the
    registry name of a system, and a name of no registry.
    """
    with contextlib.suppress(Exception):  # read for failure records too, whatever state the registries are in
        from tabarena.method.registry import registered_outside
        from tabarena.models import get_model_registry
        from tabarena.systems import get_system_registry

        if registered_outside(name):
            return name
        models = get_model_registry()
        for _ in models:  # the entry a display name finds can be found by its own name through an earlier one
            found = next(
                (
                    key
                    for key, info in models.items()
                    if info.method_metadata is not None
                    and name in (info.method_metadata.display_name, info.method_metadata.method)
                ),
                None,
            )
            if found in (None, name):
                break
            name = found
        if name in models:
            return name
        for key, info in get_system_registry().items():
            if info.config_generator.name == name:
                return key
    return name


def run_name(name: str) -> str:
    """The name a run builds the method ``name`` by: a system's is the name of its config generator."""
    name = registry_name(name)
    with contextlib.suppress(Exception):
        from tabarena.systems import get_system_registry

        info = get_system_registry().get(name)
        if info is not None:
            return info.config_generator.name
    return name


def frozen(name: str) -> dict:
    """What a version of the method ``name`` freezes, as it is now.

    Its kind, the settings of :data:`COMPUTATION`, the pipeline elements, the default config, and the count and
    hash of its first ``CONFIGS`` configs, so a changed search space is a version too.
    """
    from tabarena.method.registry import method_entry
    from tabarena.method.settings import settings_of

    entry = method_entry(run_name(name))
    default = entry.config(0)
    settings = settings_of(entry.cls, default)
    return {
        "kind": entry.leaderboard_kind,
        # a method without fallback steps freezes what it froze before they existed
        "settings": _plain(
            {name: getattr(settings, name) for name in COMPUTATION if name != "fallbacks" or settings.fallbacks}
        ),
        "pipeline": _plain(settings.pipeline.refs()),
        "default_config": _plain(default),
        "configs": _config_list(entry),
    }


def environment() -> dict:
    """The versions of the packages a method's settings are read from, as far as they are installed."""
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for package in ("autogluon.core", "autogluon.tabular", "numpy"):
        with contextlib.suppress(PackageNotFoundError):
            found[package] = version(package)
    return found


def fingerprint(what: dict) -> str:
    """The hash an entry stores of what it froze."""
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]


def _home(name: str) -> Path | None:
    """The folder of the model or system package that registers ``name``; ``None`` for a method of no registry."""
    with contextlib.suppress(Exception):  # read for failure records too, whatever state the registries are in
        from tabarena.models._registry import model_folder
        from tabarena.systems._registry import system_folder

        return model_folder(name) or system_folder(name)
    return None


def history_file(name: str, folder: str | Path | None = None) -> Path:
    """The file that holds the history of the method ``name``; one for every name of it.

    In ``folder``, a file of the method's own (``<method>.json``). Without one, the :data:`HISTORY_FILE` of the
    model or system folder that registers the method, which holds the histories of every method of that folder,
    or for a method that no folder registers a file of its own in :data:`FOLDER`.
    """
    name = registry_name(name)
    home = _home(name) if folder is None else None
    if home is not None:
        return home / HISTORY_FILE
    return Path(FOLDER if folder is None else folder) / f"{re.sub(r'[^A-Za-z0-9._+-]', '_', name)}.json"


def _shared(file: Path) -> bool:
    return file.name == HISTORY_FILE


def _history_content(name: str, folder: str | Path | None = None) -> dict | None:
    """The history of ``name`` as its file holds it (``method``, ``versions``, ``derived_from``); ``None`` without."""
    file = history_file(name, folder)
    if not file.exists():
        return None
    content = json.loads(file.read_text())
    return content.get(registry_name(name)) if _shared(file) else content


def _write_history(name: str, folder: str | Path | None, content: dict) -> None:
    """Write the history of ``name``, keeping the other histories of a shared file."""
    file = history_file(name, folder)
    file.parent.mkdir(parents=True, exist_ok=True)
    if _shared(file):
        whole = json.loads(file.read_text()) if file.exists() else {}
        whole[registry_name(name)] = content
        content = dict(sorted(whole.items()))
    file.write_text(json.dumps(content, indent=1, sort_keys=True) + "\n")


def read_history(name: str, folder: str | Path | None = None) -> list[Version]:
    """The versions of the method ``name``, oldest first; none for a method without a history."""
    content = _history_content(name, folder)
    return [] if content is None else [Version(**entry) for entry in content["versions"]]


def derived_from(name: str, folder: str | Path | None = None) -> Origin | None:
    """The method that ``name`` was made from; ``None`` for a method that was not made from another."""
    content = _history_content(name, folder)
    stated = content.get("derived_from") if content else None
    return Origin(**stated) if stated else None


def lineage(name: str, folder: str | Path | None = None) -> list[Origin]:
    """The methods that ``name`` comes from, the nearest first; empty for a method that was not made from another."""
    found, seen = [], {registry_name(name)}
    while (origin := derived_from(name, folder)) is not None and origin.method not in seen:
        found.append(origin)
        seen.add(origin.method)
        name = origin.method
    return found


def lineage_cycle(name: str, folder: str | Path | None = None) -> list[str] | None:
    """The methods of a circle in where ``name`` comes from, starting at the one stated twice; ``None`` without one."""
    walked = [registry_name(name)]
    while (origin := derived_from(walked[-1], folder)) is not None:
        if origin.method in walked:
            return [*walked[walked.index(origin.method) :], origin.method]
        walked.append(origin.method)
    return None


def current_version(name: str, folder: str | Path | None = None) -> str:
    """The version of the method ``name`` its history ends with; empty for a method without a history."""
    versions = read_history(name, folder)
    return versions[-1].version if versions else ""


def method_version(name: str, settings: Any = None) -> str:
    """The version a record of the method ``name`` states.

    The one its settings state, else the one its history (:func:`history_file`) ends with. A record written without
    the settings (a failure before the method was built) reads the history first, and the class of a method
    without one. Empty for a method that has neither.
    """
    stated = str(getattr(settings, "version", "") or "")
    if stated:
        return stated
    current = current_version(name)
    if current or settings is not None:
        return current
    with contextlib.suppress(Exception):  # a failure record is written whatever state the method is in
        from tabarena.method.registry import method_entry
        from tabarena.method.settings import settings_of

        entry = method_entry(run_name(name))
        return str(settings_of(entry.cls, entry.config(0)).version or "")
    return ""


def _changes(old: Any, new: Any, path: str = "") -> list[str]:
    """The dotted paths at which two frozen values differ; an entry of a list is named by its position."""
    if isinstance(old, dict) and isinstance(new, dict):
        keys = sorted(set(old) | set(new))
        return [p for key in keys for p in _changes(old.get(key), new.get(key), f"{path}.{key}" if path else key)]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [p for at, (a, b) in enumerate(zip(old, new, strict=True)) for p in _changes(a, b, f"{path}[{at}]")]
    return [] if old == new else [path]


def _origin_fault(name: str, folder: str | Path | None) -> str | None:
    """What is wrong with where the history of ``name`` says the method comes from; ``None`` when nothing is."""
    circle = lineage_cycle(name, folder)
    if circle is not None:
        return f"{name}: the histories state a circle of methods made from each other: {' from '.join(circle)}."
    origin = derived_from(name, folder)
    if origin is not None and origin.version not in {v.version for v in read_history(origin.method, folder)}:
        return (
            f"{name}: its history says it was made from version {origin.version!r} of {origin.method}, and the "
            f"history of {origin.method} has no such version."
        )
    return None


def stale(name: str, folder: str | Path | None = None) -> str | None:
    """Why the history of the method ``name`` does not cover its settings as they are; ``None`` when it does."""
    from tabarena.method.registry import method_entry
    from tabarena.method.settings import settings_of

    versions = read_history(name, folder)
    if not versions:
        return f"{name} has no settings history: python -P -m tabarena.method.history freeze {name}"
    edited = [v.version for v in versions if fingerprint(v.frozen) != v.fingerprint]
    if edited:
        return f"{name}: the entries of the versions {edited} were edited after they were frozen."
    unfounded = _origin_fault(name, folder)
    if unfounded is not None:
        return unfounded
    entry = method_entry(run_name(name))
    stated = settings_of(entry.cls, entry.config(0)).version
    last, now = versions[-1], frozen(name)
    if stated and stated != last.version:
        return (
            f"{name}: the class states version {stated!r}, its history ends with {last.version!r}. Freeze the "
            f"version the class states: python -P -m tabarena.method.history freeze {name} --version {stated} "
            '--note "what changed"'
        )
    if now != last.frozen:
        changed = ", ".join(_changes(last.frozen, now))
        here = environment()
        moved = {p: f"{last.environment[p]} then, {v} now" for p, v in here.items() if last.environment.get(p, v) != v}
        packages = f" Packages differ from those of the entry ({moved}), which can be the cause." if moved else ""
        return (
            f"{name}: {changed} changed since version {last.version}.{packages} A change to what a method "
            f'computes is a new version: python -P -m tabarena.method.history freeze {name} --note "what changed"'
        )
    return None


class FreezeRefusedError(ValueError):
    """:func:`freeze` writes nothing: what it was asked for is no next entry of the history."""


def freeze(
    name: str,
    *,
    version: str | None = None,
    note: str = "",
    today: str | None = None,
    folder: str | Path | None = None,
    code_change: bool = False,
    derived_from: str | None = None,
    before_release: bool = False,
    write: bool = True,
) -> Version | None:
    """Append the settings of the method ``name`` as they are to its history, as a new version.

    Versions count from the first release of the benchmark. Until then a history has one entry, and a change is
    written into that entry (``before_release``) with no new version.

    Args:
        name: The registry name.
        version: The name of the new version; the first whole number no version has when ``None``.
        note: What changed against the version before.
        today: The date of the entry; today's when ``None``.
        folder: The folder of the histories.
        code_change: Freeze a version although the last entry holds these settings: the code of the method
            changed what it computes (its wrapper, the pin of its package), which no setting shows. With
            ``before_release`` the one entry is written again with the note and no version is added.
        derived_from: The method this one was made from, for the first entry of a new method: the history
            then states that method and the version it has now (:func:`lineage`).
        before_release: Write the settings as they are into the one entry of the history, which keeps its
            version, for a change made before the first release. A history without an entry gets its first one.
            The entry has one note: a new note replaces the one it had.
        write: Write the history file. ``False`` returns the entry, or raises the refusal, and writes nothing.

    Returns:
        The new entry (with ``before_release`` the entry as it is written), or ``None`` when the last entry holds
        these settings already and no code changed.

    Raises:
        FreezeRefusedError: The history has a version of that name, the name cannot name a version, a code
            change comes without a note of what changed, ``derived_from`` comes with a history that has an
            entry, names the method itself or names a method without a history, or ``before_release`` comes
            with ``version`` or with a change to a history of several versions.
    """
    versions, now = read_history(name, folder), frozen(name)
    if code_change and not note:
        raise FreezeRefusedError("A version for a change in the code needs a note of what changed.")
    origin = (_history_content(name, folder) or {}).get("derived_from")
    if derived_from is not None:
        parent = registry_name(derived_from)
        if versions:
            raise FreezeRefusedError(
                f"{name} has a history: where a method comes from is stated with its first version."
            )
        if parent == registry_name(name) or not current_version(parent, folder):
            raise FreezeRefusedError(
                f"{name} cannot be made from {derived_from}: name another method that has a history."
            )
        origin = {"method": parent, "version": current_version(parent, folder)}
    if before_release and version is not None:
        raise FreezeRefusedError(f"{name}: the entry that is written again before the first release keeps its version.")
    if versions and versions[-1].frozen == now and not code_change:
        return None
    if before_release and len(versions) > 1:
        raise FreezeRefusedError(
            f"{name}: only the one entry of a history is written again before the first release. The history "
            f"has {len(versions)} versions, so its next change is a new version."
        )
    if before_release and versions:
        version, note, versions = versions[0].version, note or versions[0].note, []
    taken = {v.version for v in versions}
    if version is None:
        version = next(str(n) for n in range(len(versions) + 1, 2 * len(versions) + 2) if str(n) not in taken)
    if version in taken:
        raise FreezeRefusedError(f"The history of {name} has a version {version!r} already.")
    if not VERSION_NAME.fullmatch(version):
        raise FreezeRefusedError(f"{version!r} cannot name a version: letters, digits, dots, hyphens and underscores.")
    new = Version(version, today or time.strftime("%Y-%m-%d"), note, fingerprint(now), now, environment())
    if not write:
        return new
    content = {"method": registry_name(name), "versions": [dataclasses.asdict(v) for v in (*versions, new)]}
    if origin:
        content["derived_from"] = origin
    _write_history(name, folder, content)
    return new


def _registry_names() -> list[str]:
    from tabarena.models import get_model_registry
    from tabarena.systems import get_system_registry

    return sorted(dict.fromkeys([*get_model_registry(), *get_system_registry()]))


def registry_methods() -> list[str]:
    """The methods of TabArena's model and system registries that a run can build, each by the name of its history."""
    from tabarena.method.legacy_registry import entry_from_registries

    built = [name for name in _registry_names() if entry_from_registries(run_name(name)) is not None]
    return sorted({registry_name(name) for name in built})


def unbuilt() -> list[str]:
    """The names of TabArena's registries that build no method of the run path, so no history covers them."""
    from tabarena.method.legacy_registry import entry_from_registries

    return [name for name in _registry_names() if entry_from_registries(run_name(name)) is None]


def _freeze_or_exit(top: argparse.ArgumentParser, name: str, **options: Any) -> Version | None:
    """:func:`freeze` for the command: a refusal ends it with the reason and without a traceback."""
    try:
        return freeze(name, **options)
    except FreezeRefusedError as refused:
        top.error(str(refused))


def main(argv: list[str] | None = None) -> int:
    """``check`` the histories against the settings as they are, or ``freeze`` new versions."""
    top = argparse.ArgumentParser(prog="python -P -m tabarena.method.history", description=__doc__)
    top.formatter_class = argparse.RawDescriptionHelpFormatter
    top.add_argument("command", choices=("check", "freeze"))
    top.add_argument("methods", nargs="*", help="registry names; every method of the registries when absent")
    top.add_argument("--version", help="freeze: the name of the new version of one method")
    top.add_argument("--note", default="", help="freeze: what changed against the version before")
    top.add_argument(
        "--code-change",
        action="store_true",
        help="freeze: a version of the named methods although their settings are the same, for a change in their "
        "code; needs --note. With --before-release the note is written into the one entry",
    )
    top.add_argument(
        "--derived-from",
        metavar="METHOD",
        help="freeze: the method the one named was made from, for the first version of a new method",
    )
    top.add_argument(
        "--before-release",
        action="store_true",
        help="freeze: write the settings as they are into the one entry of each history, which keeps its version; "
        "for a change before the first release of the benchmark",
    )
    top.add_argument("--folder", help="the folder of the histories; the one of TabArena's registries when absent")
    args = top.parse_args(argv)
    named: dict[str, str] = {}
    for name in args.methods:  # two names of one method are one history
        named.setdefault(registry_name(name), name)
    names = list(named.values()) or registry_methods()
    from tabarena.method.registry import method_entry

    for name in names:
        try:
            method_entry(run_name(name))
        except KeyError:
            top.error(f"{name} builds no method: {args.command} takes the names a run builds a method by")
    if args.command == "check":
        given = {"--version": args.version, "--note": args.note, "--code-change": args.code_change}
        given |= {"--derived-from": args.derived_from, "--before-release": args.before_release}
        if any(given.values()):
            top.error(f"check freezes nothing: {', '.join(flag for flag, value in given.items() if value)}")
        found = [why for name in names if (why := stale(name, args.folder)) is not None]
        print("\n".join(found) if found else f"The histories of {len(names):,} methods cover their settings.")
        if not args.methods and unbuilt():
            print(f"No method of the run path, so without a history: {', '.join(unbuilt())}.")
        return 1 if found else 0
    if args.version and len(names) != 1:
        top.error("--version names the new version of one method")
    if args.code_change and not (args.methods and args.note):
        top.error("--code-change names its methods and comes with --note")
    if args.derived_from and not (args.methods and len(names) == 1):
        top.error("--derived-from names where one method comes from")
    options = {"version": args.version, "note": args.note, "folder": args.folder, "code_change": args.code_change}
    options |= {"derived_from": args.derived_from, "before_release": args.before_release}
    for name in names:  # a refusal for one method ends the command before a history of another is written
        _freeze_or_exit(top, name, **options, write=False)
    for name in names:
        new = _freeze_or_exit(top, name, **options)
        if new is not None:
            origin = derived_from(name, args.folder)
            made = f", made from {origin.method} at version {origin.version}" if origin else ""
            print(f"{name}: version {new.version} frozen ({new.fingerprint}){made}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
