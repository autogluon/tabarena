"""The process of one certify run: ``python -P -m tabarena.certify.child <spec file>`` runs a work item.

The spec file is JSON with the item and the folders of its run. With ``fork`` the item runs in a fork of this
process after it has imported what the method imports, the way a worker starts a method that may fork; the
parent waits and kills a child that hangs. With ``observe`` the process writes what a check reads: the packages
its timed phases imported, the files it opened below a download cache with their sha256, the hosts it called
in each phase, and the TabArena modules and distributions a fit loaded.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import ipaddress
import json
import os
import re
import signal
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

CACHE_VARS = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TORCH_HOME",
    "XDG_CACHE_HOME",
    "TABPFN_MODEL_CACHE_DIR",
)
"""Environment variables that name a folder downloads are kept in."""
PHASES = ("warmup", "fit", "prepare_predict", "predict")
HOST_EVENTS = ("socket.getaddrinfo", "socket.gethostbyname", "socket.connect")
"""The audit events of Python's socket module that name a host: a lookup, or the connection of a stream socket."""
EXIT_OK, EXIT_FAILED, EXIT_HANG, EXIT_CRASH = 0, 3, 124, 70


def cache_roots(env: dict[str, str] | None = None) -> list[str]:
    """The folders a method's downloads are kept in: ``~/.cache`` and what the environment names."""
    env = os.environ if env is None else env
    roots = [str(Path.home() / ".cache"), *(env[name] for name in CACHE_VARS if env.get(name))]
    return sorted({str(Path(root).expanduser().resolve()) for root in roots})


def own_addresses() -> frozenset[str]:
    """The names and the addresses of this machine. A call to one of them stays on the machine."""
    import psutil

    found = {"localhost", socket.gethostname()}
    for addresses in psutil.net_if_addrs().values():
        found.update(str(address.address).split("%")[0] for address in addresses)
    return frozenset(found)


def stays_local(host: str, own: frozenset[str] = frozenset()) -> bool:
    """Whether a call to ``host`` stays on this machine or its link: its own names and addresses, loopback,
    the unspecified address and link-local addresses (where a cloud serves the metadata of a machine).
    """
    host = host.split("%", maxsplit=1)[0]
    if not host or host in own:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified or address.is_link_local


def sha256_of(path: str | Path) -> str:
    """The sha256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _other_model_folders(method: str) -> tuple[str, ...]:
    """The module prefixes of the model folders of TabArena's registry that are not the method's own.

    The registry imports every model's folder to find one, so a fit has them loaded without running their code.
    """
    utils = sys.modules.get("tabarena.models.utils")
    try:
        own = None if utils is None else utils.get_model_info_from_name(method)
    except (KeyError, ValueError):
        own = None
    others = []
    for name, module in sys.modules.copy().items():
        parts = name.split(".")
        if parts[:2] != ["tabarena", "models"] or len(parts) != 4 or parts[3] != "info":
            continue
        if own is None or not any(value is own for value in vars(module).values()):
            others.append(".".join(parts[:3]))
    return tuple(others)


def loaded_code(method: str) -> dict[str, dict[str, str]]:
    """The TabArena modules this process has loaded for ``method`` with the sha256 of their files, and the version
    of every other distribution a loaded module belongs to. The folders of other registry models are left out.

    A distribution is named in its normalized form (PEP 503, ``data-foundry``), so the name does not depend on
    whether the distribution is installed from a wheel or editable from a checkout.
    """
    modules = {}
    others = _other_model_folders(method)
    for name, module in sorted(sys.modules.copy().items()):
        file = getattr(module, "__file__", None)
        if any(name == other or name.startswith(other + ".") for other in others):
            continue
        if name.split(".")[0] == "tabarena" and not name.startswith("tabarena.certify") and file:
            modules[name] = sha256_of(file)
    owners = importlib.metadata.packages_distributions()
    packages = {}
    for top in sorted({name.split(".")[0] for name in sys.modules.copy()} - set(sys.stdlib_module_names)):
        for distribution in owners.get(top) or (top,):  # an editable install lists no modules: try its own name
            try:
                packages[re.sub(r"[-_.]+", "-", distribution).lower()] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                continue
    packages.pop("tabarena", None)  # its modules are hashed file by file
    return {"modules": modules, "packages": packages}


class Watch:
    """Reads the process around the phases of a run: imports inside the two clocks, files opened below a cache,
    and hosts that Python's socket module looked up or connected to.
    """

    def __init__(self, roots: list[str], method: str):
        self.method = method
        self.roots = tuple(root.rstrip("/") + "/" for root in roots)
        self.phase = "setup"
        self.opened: dict[str, set[str]] = {}
        self.hosts: dict[str, set[str]] = {}
        self.imports: dict[str, dict[str, Any]] = {}
        self._before: dict[str, Any] = {}
        self._own = own_addresses()

    def audit(self, event: str, args: tuple) -> None:
        """The audit hook: note a file that is opened below a download cache, and a host that is called."""
        if event in HOST_EVENTS:
            with contextlib.suppress(Exception):  # a hook that raises would break the call it reads
                self._called(event, args)
            return
        if event != "open" or not args or not isinstance(args[0], str):
            return
        path = args[0] if args[0].startswith("/") else os.path.abspath(args[0])
        if path.startswith(self.roots):
            self.opened.setdefault(self.phase, set()).add(path)

    def _called(self, event: str, args: tuple) -> None:
        if event == "socket.connect":
            # A datagram socket that connects sends nothing, and the address of a Unix socket is a path.
            if args[0].type != socket.SOCK_STREAM or not isinstance(args[1], tuple):
                return
            host = args[1][0]
        else:
            host = args[0]
        if isinstance(host, bytes):
            host = host.decode(errors="replace")
        if isinstance(host, str) and not stays_local(host, self._own):
            self.hosts.setdefault(self.phase, set()).add(host)

    def observe(self, phase: str, start: bool) -> None:
        """The recorder's observer: the phase that is open, and the loaded modules around each clock."""
        from tabarena.utils.timing_audit import EnvironmentSnapshot

        if phase not in PHASES:
            return
        self.phase = phase if start else "between"
        if phase in ("fit", "predict"):
            if start:
                self._before[phase] = EnvironmentSnapshot.take()
            elif phase in self._before:
                self.imports[phase] = EnvironmentSnapshot.take().diff(self._before.pop(phase))

    def report(self) -> dict[str, Any]:
        """What was seen, with the sha256 and the size of every opened file that is still there."""
        files = {}
        for path in sorted(set().union(*self.opened.values()) if self.opened else ()):
            if Path(path).is_file() and not path.endswith((".lock", ".pyc")):
                files[path] = {"sha256": sha256_of(path), "bytes": Path(path).stat().st_size}
        return {
            "imports": self.imports,
            "opened": {phase: sorted(paths) for phase, paths in self.opened.items()},
            "hosts": {phase: sorted(hosts) for phase, hosts in self.hosts.items()},
            "files": files,
            "roots": [root.rstrip("/") for root in self.roots],
            "pid": os.getpid(),
            **loaded_code(self.method),
        }


def _run(spec: dict[str, Any]) -> int:
    from tabarena.run import RunEnv, WorkItem, recorder, run_item

    item = WorkItem.from_dict(spec["item"])
    hub = Path(spec["hub"]) if spec.get("hub") else None
    env = RunEnv(out=Path(spec["out"]), scratch=Path(spec["scratch"]), hub=hub)
    watch = None
    if spec.get("observe"):
        watch = Watch(sorted({*cache_roots(), *([str(hub.resolve())] if hub else [])}), item.method)
        sys.addaudithook(watch.audit)
        recorder.OBSERVERS.append(watch.observe)
    record = run_item(item, env=env)
    if watch is not None:
        (env.out / "child_report.json").write_text(json.dumps(watch.report(), indent=1))
    return EXIT_OK if record.status == "ok" else EXIT_FAILED


def _fork(spec: dict[str, Any]) -> int:
    """Import as a worker does, fork, run the item in the child, and kill a child that hangs."""
    from tabarena.method import preload

    preload([spec["item"]["method"]])
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        code = EXIT_CRASH
        try:
            os.setsid()
            code = _run(spec)
        except BaseException:
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    deadline = time.monotonic() + float(spec["timeout_s"])
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done == pid:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return EXIT_HANG


def main(argv: list[str] | None = None) -> int:
    """Run the item of a spec file; the record is in the item's folder below the spec's ``out``."""
    argv = sys.argv[1:] if argv is None else argv
    spec = json.loads(Path(argv[0]).read_text())
    return _fork(spec) if spec.get("fork") else _run(spec)


if __name__ == "__main__":
    sys.exit(main())
