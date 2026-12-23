"""The certificate of a method version: what its key covers, the verdict of every check, and where it is kept.

The key is a hash of its inputs, and the certificate stores the inputs next to it: the method's class, config
list and settings with their seven pipeline elements, the TabArena modules a fit loaded with the sha256 of each
file, and the version of every distribution a loaded module belongs to. :func:`stale` computes the same inputs
again from what is installed, so a certificate holds exactly until one of them changes.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tabarena.method import method_entry, settings_of

CERTIFY_VERSION = 3
"""Changes when what the checks run or store changes, so every certificate is made again.

A rule that only reads the stored numbers of a check in another way does not change it: the certificates that hold
the numbers are judged by the rule when they are read (:data:`JOINT_GATES`).
"""
JOINT_GATES = ("predicts_rows_jointly", "predicts_rows_jointly_at_size")
"""The gates a certificate can hold as properties, recorded with their shifts and without a verdict."""
ENV_CERTIFICATES = "TABARENA_CERTIFICATES"
"""The folder certificates are kept in; ``<TabArena cache>/certificates`` when not set."""
TIERS = ("fast", "contamination")
PASSING = ("pass", "skip")
"""The statuses of a gate that let a method be scheduled."""
_BESIDE_THE_MODEL = ("validation", "calibration", "decision")
"""The pipeline elements that change nothing of what a model reads of a row (:func:`read_elements`)."""


def _sha256(path: str | Path) -> str:
    """The hash of a file; of a Python file, the hash of its code without comments and docstrings.

    A change to a comment or a docstring leaves what the code computes as it was, so it keeps a certificate.
    A file that does not parse is hashed as its bytes.
    """
    data = Path(path).read_bytes()
    if str(path).endswith(".py"):
        try:
            tree = ast.parse(data)
        except (SyntaxError, ValueError):
            pass
        else:
            return hashlib.sha256(ast.dump(_without_docstrings(tree)).encode()).hexdigest()
    return hashlib.sha256(data).hexdigest()


def _without_docstrings(tree: ast.AST) -> ast.AST:
    """``tree`` without its string statements: docstrings of modules, classes and functions, and the strings under
    attributes that document them (ast keeps no comments).
    """
    for node in ast.walk(tree):
        for name in ("body", "orelse", "finalbody"):
            body = getattr(node, name, None)
            if isinstance(body, list) and body and isinstance(body[0], ast.stmt):
                kept = [stmt for stmt in body if not _is_string(stmt)]
                setattr(node, name, kept or [ast.Pass()])
    return tree


def _is_string(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def method_inputs(method: str, configs: tuple[int, ...] = (0,)) -> dict[str, Any]:
    """The part of a key that follows from the registry: the class, its file, the config list and the settings.

    A config list given as a function has no end, so its part of the key is the configs that were certified.
    """
    entry = method_entry(method)
    try:
        source = _sha256(inspect.getfile(entry.cls))
    except (TypeError, OSError):
        source = ""
    listed = {str(c): entry.config(c) for c in configs} if callable(entry.configs) else [dict(c) for c in entry.configs]
    settings = settings_of(entry.cls, entry.config(configs[0]))
    stated = {f.name: getattr(settings, f.name) for f in dataclasses.fields(settings) if f.name != "pipeline"}
    return {
        "method": method,
        "kind": entry.kind,
        "class": f"{entry.cls.__module__}.{entry.cls.__qualname__}",
        "class_file": source,
        "configs": hashlib.sha256(json.dumps(_jsonable(listed), sort_keys=True).encode()).hexdigest(),
        "settings": _jsonable(stated),
        "pipeline": _jsonable({slot: dataclasses.asdict(ref) for slot, ref in settings.pipeline.refs().items()}),
    }


def code_inputs(modules: list[str], packages: list[str]) -> dict[str, Any]:
    """The part of a key that follows from the installed code: the files of ``modules`` and the versions of
    ``packages`` as they are now. A module or a distribution that is gone is ``absent``.
    """
    hashed = {}
    for name in sorted(modules):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        origin = None if spec is None else spec.origin
        hashed[name] = _sha256(origin) if origin and Path(origin).is_file() else "absent"
    versions = {}
    for name in sorted(packages):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "absent"
    return {"modules": hashed, "packages": versions}


def key_of(inputs: dict[str, Any]) -> str:
    """The key of a certificate: 16 hex characters of the sha256 of its inputs."""
    return hashlib.sha256(json.dumps(_jsonable(inputs), sort_keys=True).encode()).hexdigest()[:16]


class CheckResult(BaseModel):
    """The verdict of one check."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: Literal["gate", "property"]
    tier: Literal["fast", "contamination"]
    status: Literal["pass", "fail", "skip", "error", "recorded"]
    value: Any = None
    detail: dict[str, Any] = Field(default_factory=dict)
    note: str = ""
    seconds: float = 0.0

    @model_validator(mode="after")
    def _judged(self) -> CheckResult:
        """A joint-prediction result that was recorded as a property, as the gate it is: judged by the shifts it
        stores (:func:`~tabarena.certify.checks.joint_status`). One without a shift counts as not checked.
        """
        if self.kind == "property" and self.name in JOINT_GATES:
            from tabarena.certify.checks import joint_status

            status, value, why = joint_status(self.detail)
            if status == "error":
                why = "not checked: the certificate stores no shift to judge, run the check again"
            self.kind, self.status, self.value = "gate", status, value
            self.note = "; ".join(part for part in (why, self.note) if part)
        return self


class Certificate(BaseModel):
    """What certify found for one method version."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    method: str
    key: str
    inputs: dict[str, Any]
    """What the key is the hash of."""
    configs: list[int]
    """The configs the checks ran on."""
    results: list[CheckResult] = Field(default_factory=list)
    observed: dict[str, Any] = Field(default_factory=dict)
    """What the runs showed and no input states: the files a fit fetched with their sha256, the versions an API
    reported, the lock hash and the machine."""
    probe: dict[str, Any] = Field(default_factory=dict)
    """How the checks ran the method: inner folds, budgets and the release of the contamination tier."""
    pipeline: dict[str, Any] = Field(default_factory=dict)
    """The pipeline elements the checks ran the method with in place of its own, by element name, as an item
    stores them (:func:`~tabarena.run.plan.stored_study`); empty for the method as registered. A certificate with a
    pipeline covers the method under that pipeline only (an entrant of a ledger that replaces elements), and is
    kept apart from the method's own (:func:`pipeline_key`)."""
    created: str = ""

    def tiers(self) -> list[str]:
        """The tiers the certificate has results of."""
        return [tier for tier in TIERS if any(result.tier == tier for result in self.results)]

    def gates(self, tier: str | None = None) -> dict[str, str]:
        """The status of every gate, of one tier or of all."""
        return {r.name: r.status for r in self.results if r.kind == "gate" and tier in (None, r.tier)}

    def properties(self) -> dict[str, Any]:
        """The value of every property that was recorded."""
        return {r.name: r.value for r in self.results if r.kind == "property" and r.status == "recorded"}

    def failing(self, tier: str | None = None) -> list[str]:
        """The gates that do not let the method be scheduled: failed, or not decided because a run broke."""
        return [name for name, status in self.gates(tier).items() if status not in PASSING]

    def passed(self, tier: str = "fast") -> bool:
        """Whether the gates of a tier that were run pass: at least one ran and none is failing."""
        return bool(self.gates(tier)) and not self.failing(tier)

    def missing(self, tier: str = "fast") -> list[str]:
        """The gates of a tier the certificate has no result of, as after a run of some checks only."""
        held = self.gates(tier)
        return [name for name in gate_names(tier) if name not in held]

    def complete(self, tier: str = "fast") -> bool:
        """Whether every gate of a tier was run and none is failing: what lets a method be scheduled."""
        return self.passed(tier) and not self.missing(tier)

    def merged(self, other: Certificate) -> Certificate:
        """This certificate with the results of ``other`` for the checks it does not hold itself.

        Raises:
            ValueError: The two have other keys.
        """
        if other.key != self.key:
            raise ValueError(f"the certificates have other keys ({self.key}, {other.key}).")
        mine = {result.name for result in self.results}
        kept = [result for result in other.results if result.name not in mine]
        return self.model_copy(update={"results": [*self.results, *kept]})

    def stale(self) -> list[str]:
        """What has changed since the certificate was made, as the paths of the inputs that differ now.

        An empty list means the certificate holds for the installed code and the registered method.
        """
        code = self.inputs.get("code", {})
        now = {
            "certify": CERTIFY_VERSION,
            "method": method_inputs(self.method, tuple(self.configs)),
            "code": code_inputs(list(code.get("modules", {})), list(code.get("packages", {}))),
        }
        if self.pipeline:
            now["pipeline"] = self.pipeline
        return _differences(self.inputs, _jsonable(now))


def _differences(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for name in sorted(set(a) | set(b)):
            out += _differences(a.get(name), b.get(name), f"{path}.{name}" if path else str(name))
        return out
    return [] if a == b else [path]


def new_certificate(
    method: str,
    configs: tuple[int, ...],
    *,
    modules: dict[str, str] | None = None,
    packages: dict[str, str] | None = None,
    pipeline: dict[str, Any] | None = None,
    **fields: Any,
) -> Certificate:
    """A certificate with the key of the method as registered and of the code a fit loaded.

    Args:
        method: The registered method.
        configs: The configs the checks ran on.
        modules: The TabArena modules a fit loaded; their files are hashed as installed.
        packages: The distributions a fit loaded modules of; their installed versions are read.
        pipeline: The pipeline elements the checks ran the method with in place of its own, as an item stores
            them; part of the key.
        **fields: Further fields of the certificate.
    """
    inputs = {
        "certify": CERTIFY_VERSION,
        "method": method_inputs(method, configs),
        "code": code_inputs(list(modules or {}), list(packages or {})),
    }
    if pipeline:
        inputs["pipeline"] = pipeline
    inputs = _jsonable(inputs)
    created = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return Certificate(
        method=method,
        key=key_of(inputs),
        inputs=inputs,
        configs=list(configs),
        pipeline=_jsonable(pipeline or {}),
        created=created,
        **fields,
    )


def gate_names(tier: str) -> tuple[str, ...]:
    """The names of the gates of a tier, in the order certify runs them."""
    from tabarena.certify.checks import CHECKS

    return tuple(check.name for check in CHECKS if check.kind == "gate" and check.tier == tier)


def certificates_folder(folder: str | Path | None = None) -> Path:
    """Where certificates are kept: ``folder``, the environment's folder, or ``<TabArena cache>/certificates``."""
    if folder is not None:
        return Path(folder)
    if os.environ.get(ENV_CERTIFICATES):
        return Path(os.environ[ENV_CERTIFICATES]).expanduser()
    from tabarena.loaders import get_tabarena_cache_root

    return get_tabarena_cache_root() / "certificates"


def pipeline_key(pipeline: dict[str, Any] | None) -> str:
    """The folder of the certificates made with ``pipeline`` next to a method's own: ``pipeline-<16 hex>``, a hash
    of the elements as an item stores them; empty for none.
    """
    return f"pipeline-{key_of(pipeline)}" if pipeline else ""


def _method_folder(method: str, folder: str | Path | None, pipeline: dict[str, Any] | None) -> Path:
    found = certificates_folder(folder) / method
    return found / pipeline_key(_jsonable(pipeline)) if pipeline else found


def write_certificate(certificate: Certificate, folder: str | Path | None = None) -> Path:
    """Write a certificate to ``<folder>/<method>/<key>.json``, merged with the one of the same key that is there.

    A certificate made with a pipeline goes to ``<folder>/<method>/<pipeline key>/<key>.json``, so the lookups of
    the method's own certificate never read it.
    """
    path = _method_folder(certificate.method, folder, certificate.pipeline) / f"{certificate.key}.json"
    if path.is_file():
        certificate = certificate.merged(Certificate.model_validate_json(path.read_text()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(certificate.model_dump_json(indent=1))
    return path


def read_certificates(
    method: str, folder: str | Path | None = None, *, pipeline: dict[str, Any] | None = None
) -> list[Certificate]:
    """The certificates of a method, newest first: of the method as registered, or those made with ``pipeline``."""
    found = [
        Certificate.model_validate_json(path.read_text())
        for path in _method_folder(method, folder, pipeline).glob("*.json")
    ]
    return sorted(found, key=lambda certificate: certificate.created, reverse=True)


def _probed(certificate: Certificate, release: str | None) -> bool:
    """Whether the contamination gate of a certificate ran on ``release``: true without a release to hold it
    against, and for a certificate without a result of that gate.
    """
    found = [result for result in certificate.results if result.name == "contamination"]
    return release is None or not found or found[0].detail.get("release", release) == release


def valid_certificate(
    method: str,
    folder: str | Path | None = None,
    *,
    tiers: tuple[str, ...] = ("fast",),
    release: str | None = None,
    pipeline: dict[str, Any] | None = None,
) -> Certificate | None:
    """The newest certificate of a method that holds for the installed code and has passed every gate of ``tiers``.

    A certificate of some checks only (``--only``) passes none of its tiers here, however its checks went.

    Args:
        method: The method.
        folder: The folder certificates are kept in.
        tiers: The tiers.
        release: The release a contamination gate has to have probed, as ``name@version``; any when ``None``.
        pipeline: The pipeline elements in place of the method's own, as an item stores them: a certificate made
            with them; the method's own certificate when ``None``.
    """
    for certificate in read_certificates(method, folder, pipeline=pipeline):
        if (
            all(certificate.complete(tier) for tier in tiers)
            and _probed(certificate, release)
            and not certificate.stale()
        ):
            return certificate
    return None


def why_no_certificate(
    method: str,
    folder: str | Path | None = None,
    *,
    tiers: tuple[str, ...] = ("fast",),
    release: str | None = None,
    pipeline: dict[str, Any] | None = None,
) -> str:
    """Why :func:`valid_certificate` finds none for a method, as one clause; empty when it finds one."""
    if valid_certificate(method, folder, tiers=tiers, release=release, pipeline=pipeline) is not None:
        return ""
    found = read_certificates(method, folder, pipeline=pipeline)
    if not found:
        return "it has no certificate"
    newest = found[0]
    failing = [name for tier in tiers for name in newest.failing(tier)]
    if failing:
        return f"the gates {failing} of its newest certificate {newest.key} do not pass"
    missing = [tier for tier in tiers if not newest.gates(tier)]
    if missing:
        return f"its newest certificate {newest.key} has no result of the tiers {missing}"
    not_run = [name for tier in tiers for name in newest.missing(tier)]
    if not_run:
        return f"its newest certificate {newest.key} lacks the gates {not_run}: only some checks were run"
    changed = newest.stale()
    shown = ", ".join(changed[:3]) + (f" and {len(changed) - 3} more" if len(changed) > 3 else "")
    other = f"the contamination gate of its newest certificate {newest.key} probed another release than {release}"
    return f"its newest certificate {newest.key} is stale ({shown} changed)" if _probed(newest, release) else other


def read_elements(pipeline: dict[str, Any]) -> dict[str, Any]:
    """The elements of ``pipeline`` a certificate of other feature steps is made and looked up with.

    ``validation``, ``calibration`` and ``decision`` are left out: they choose the rows a fit holds out or act on each
    row's prediction alone, so what the model reads of a row and of its group does not depend on them.
    """
    return {name: element for name, element in pipeline.items() if name not in _BESIDE_THE_MODEL}


def why_not_covered(method: str, pipeline: dict[str, Any], folder: str | Path | None = None) -> str:
    """Why no certificate made with ``pipeline`` says how ``method`` treats groups with it, as one clause; empty when
    one does: its ``respects_groups`` passed and it holds for the installed code.

    The feature steps of a pipeline decide what a model reads of a row and of its group, which the method's own
    certificate does not cover. Only the elements of :func:`read_elements` count.
    """
    for certificate in read_certificates(method, folder, pipeline=read_elements(pipeline)):
        if certificate.gates("fast").get("respects_groups") == "pass" and not certificate.stale():
            return ""
    return "it replaces feature steps and has no certificate made with them in which respects_groups passes"


def _other_model(certificate: Certificate) -> list[str]:
    """What has changed since a certificate was made that can make the method load another model: its class, configs
    and settings, a module next to its class, or an installed package. The rest of TabArena cannot, and neither can
    the ``info.py`` next to the class: it holds metadata, and its ``prefetch_weights`` fills the download cache
    without a say in what the class loads.
    """
    package = "code.modules." + certificate.inputs.get("method", {}).get("class", "").rsplit(".", 2)[0]
    return [
        path
        for path in certificate.stale()
        if path not in ("certify", f"{package}.info")
        and (not path.startswith("code.modules.") or path.startswith(f"{package}."))
    ]


def leak_faults(
    method: str, folder: str | Path | None = None, *, pretrained: bool = True, release: str | None = None
) -> list[str]:
    """Why the leak check of a pretrained method does not stand, one sentence each; empty when it does.

    A model pretrained on tables may know the test rows of a release, which the contamination tier probes. The
    newest certificate with a result of that tier decides, also when code outside the model changed since: such a
    change trains no other weights.

    Args:
        method: The registered method.
        folder: The folder certificates are kept in.
        pretrained: Whether the method starts from pretrained weights. One that does not has nothing to probe.
        release: The release the tier has to have probed, as ``name@version``; any when ``None``.
    """
    if not pretrained:
        return []
    run = f"python -P -m tabarena.certify {method} --tier contamination --release {release or '<name@version>'}"
    held = [found for found in read_certificates(method, folder) if "contamination" in found.gates("contamination")]
    probed = [found for found in held if _probed(found, release)]
    if not held:
        return [f"{method} is pretrained and has no certificate of the contamination tier: {run}."]
    if not probed:
        return [f"{method} is pretrained and its contamination tier probed another release than {release}: {run}."]
    newest = probed[0]
    result = next(result for result in newest.results if result.name == "contamination")
    if result.status != "pass":
        why = f" ({result.note.rstrip('.')})" if result.note else ""
        return [f"{method} is pretrained and its contamination tier did not pass: {result.status}{why}."]
    changed = _other_model(newest)
    if changed:
        shown = ", ".join(changed[:3]) + (f" and {len(changed) - 3} more" if len(changed) > 3 else "")
        return [f"{method} may load another model since its contamination tier passed ({shown} changed): {run}."]
    return []
