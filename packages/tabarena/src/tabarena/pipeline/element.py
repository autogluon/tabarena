"""Pipeline elements: the decorator that names one, and the reference a run record stores."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

_ELEMENTS: dict[tuple[str, int], type] = {}
RECORDED_WHEN_SET = {"recorded_when_set": True}
"""Metadata of a dataclass field that a reference holds only under another value than its default. A parameter that
states a constant of the element takes it, so that references without the parameter name the same element."""


@dataclass(frozen=True)
class ElementRef:
    """An element as a record stores it: id, version and parameters, enough for :func:`from_ref`."""

    id: str
    version: int
    params: dict


def element(id: str, *, version: int):
    """Class decorator that registers a frozen dataclass as the pipeline element ``id`` at ``version``.

    The dataclass fields are the recorded parameters of the element, so they hold plain data
    (numbers, strings, tuples, dicts, ``None``) or other elements. Change the version whenever the
    same parameters would give another result. Versions count from the first release of an arena's
    results: until then an element stays at version 1 while it changes, since no result that names it
    is published.
    """

    def register(cls: type) -> type:
        if not (dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen):
            raise TypeError(f"{cls.__name__} has to be a frozen dataclass to be a pipeline element.")
        known = _ELEMENTS.get((id, version))
        if known is not None and (known.__module__, known.__qualname__) != (cls.__module__, cls.__qualname__):
            raise ValueError(f"Element {id!r} version {version} is already {known.__module__}.{known.__qualname__}.")
        _ELEMENTS[(id, version)] = cls
        cls.element_id, cls.element_version = id, version
        return cls

    return register


def is_element(obj: Any) -> bool:
    """Whether ``obj`` is an instance of a registered element class."""
    return hasattr(type(obj), "element_id") and not isinstance(obj, type)


def ref_of(obj: Any) -> ElementRef:
    """The reference of an element: its id, its version and its parameters as JSON-able data.

    A parameter whose field carries :data:`RECORDED_WHEN_SET` is left out at its default.
    """
    if not is_element(obj):
        raise TypeError(f"{obj!r} is not a pipeline element (its class lacks the @element decorator).")
    params = {
        f.name: _plain(getattr(obj, f.name))
        for f in dataclasses.fields(obj)
        if not (f.metadata.get("recorded_when_set") and getattr(obj, f.name) == f.default)
    }
    return ElementRef(type(obj).element_id, type(obj).element_version, params)


def from_ref(ref: ElementRef | dict) -> Any:
    """Rebuild the element a reference names.

    Raises:
        ValueError: This code has no element of that id at that version. A version is raised when a result
            changes, so a batch planned before such a change names a version this code no longer has.
    """
    if isinstance(ref, dict):
        ref = ElementRef(ref["id"], ref["version"], ref["params"])
    cls = _ELEMENTS.get((ref.id, ref.version))
    if cls is None:
        versions = sorted(version for id, version in _ELEMENTS if id == ref.id)
        if not versions:
            raise ValueError(
                f"No element {ref.id!r} is registered at any version. An element is registered when its module "
                "is imported, and a reference written by other code can name one this code does not have."
            )
        raise ValueError(
            f"No element {ref.id!r} at version {ref.version} is registered: this code has version "
            f"{', '.join(map(str, versions))} of it. A reference to another version was written by other code, "
            "as in a batch planned before the element changed. Run it with the code it was planned with, or "
            "plan the batch again."
        )
    return cls(**{name: _rebuild(value) for name, value in ref.params.items()})


def class_of(id: str) -> type | None:
    """The class of the element ``id`` at the newest version this code registers; ``None`` for an unknown id."""
    versions = [version for found, version in _ELEMENTS if found == id]
    return _ELEMENTS[(id, max(versions))] if versions else None


def acts_on(obj: Any) -> str | None:
    """The dataset subset outside which an element changes nothing (``acts_on`` of its class), as a key of the
    arena's subset catalog; ``None`` for an element that can change any task.
    """
    return getattr(type(obj), "acts_on", None)


def newest(id: str) -> Any:
    """The element ``id`` at the newest version this code registers, with its default parameters.

    Raises:
        ValueError: No element of that id is registered.
    """
    versions = sorted(version for found, version in _ELEMENTS if found == id)
    if not versions:
        raise ValueError(f"No element {id!r} is registered; an element is registered when its module is imported.")
    return _ELEMENTS[(id, versions[-1])]()


def _plain(value: Any) -> Any:
    if is_element(value):
        return dataclasses.asdict(ref_of(value))
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _rebuild(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"id", "version", "params"}:
        return from_ref(value)
    if isinstance(value, list):
        return tuple(_rebuild(v) for v in value)
    if isinstance(value, dict):
        return {k: _rebuild(v) for k, v in value.items()}
    return value
