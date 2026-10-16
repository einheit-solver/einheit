"""The algorithm registry, as the Python package sees it.

A structure's algorithm realizations are **references** in the model — ``Algorithm(id)``,
``Cuts(id)``, a formulation's ``lazy(id)`` and ``price(id)``, each optionally with a version
requirement — resolved by string in the core when a model is solved (``einheit.form._core``, the
architecture page ``algorithms``). An unresolvable reference is never an error: the structure's
formulations stand in. Algorithms run in the core; Python names them and nothing else.

einheit's own algorithms are ``einheit.<name>``. Any other is an item of a **plugin**, a shared
library loaded through einheit's plugin C ABI and named ``<plugin>.<item>``; its version is its
plugin's. A plugin is installed into the user plugin folder with ``cargo einheit install <crate>``,
the folder the ``einheit`` package reads (:mod:`einheit._plugins`), and
:func:`einheit.configure_plugins` leaves installed plugins out here too.

The installed libraries are loaded before the first solve, once per process, and by
:func:`load_installed`, which loads any installed since; :func:`load` loads one by path. A library
in the folder that cannot be loaded is skipped with a :class:`einheit.PluginWarning`. Loading a
library runs its code: install only plugins you trust.
"""

from __future__ import annotations

import os
import threading
import warnings
from dataclasses import dataclass

from einheit._plugins import PluginWarning, installed_libraries
from einheit.form import _core
from einheit.form.errors import PluginError, SchemaError

__all__ = [
    "AlgorithmInfo",
    "PluginInfo",
    "algorithms",
    "check_requirement",
    "ensure_installed",
    "load",
    "load_installed",
    "plugins",
    "reference_spec",
    "split_spec",
]

_lock = threading.Lock()
_installed_loaded = False


@dataclass(frozen=True, slots=True)
class PluginInfo:
    """A plugin library loaded into the registry."""

    name: str
    version: str
    path: str


def load(path: str | os.PathLike[str]) -> PluginInfo:
    """Load the plugin library at ``path``, once per process, and return its plugin. Every later
    solve can name its algorithms.

    Raises :class:`~einheit.form.errors.PluginError` when the library cannot be loaded or its
    plugin is refused."""
    text = os.fspath(path)
    try:
        name, version = _core.load_plugin(text)
    except ValueError as error:
        raise PluginError(str(error)) from error
    return PluginInfo(name, version, text)


def load_installed() -> tuple[PluginInfo, ...]:
    """Load every plugin library in the user plugin folder that is not loaded yet, and return
    every plugin loaded so far. A solve calls it once per process, before its first solve; call it
    again after installing a plugin. A library that cannot be loaded is skipped with a
    :class:`einheit.PluginWarning`."""
    global _installed_loaded
    with _lock:
        loaded = {p.path for p in plugins()}
        for _plugin, path in installed_libraries():
            if path in loaded:
                continue
            try:
                _ = load(path)
            except PluginError as error:
                warnings.warn(
                    f"einheit: the installed plugin library {path!r} is skipped: {error}",
                    PluginWarning,
                    stacklevel=2,
                )
        _installed_loaded = True
    return plugins()


def ensure_installed() -> None:
    """:func:`load_installed`, once per process: what a solve calls before it resolves a
    reference."""
    if not _installed_loaded:
        _ = load_installed()


def plugins() -> tuple[PluginInfo, ...]:
    """Every plugin library loaded so far, in load order."""
    return tuple(PluginInfo(name, version, path) for path, name, version in _core.loaded_plugins())


@dataclass(frozen=True, slots=True)
class AlgorithmInfo:
    """An algorithm a solve can name."""

    id: str
    version: str
    kind: str
    """``oracle``, ``separator`` or ``pricer``."""


def algorithms() -> tuple[AlgorithmInfo, ...]:
    """Every algorithm a solve resolves references against — einheit's own and every installed
    plugin's — sorted by id."""
    ensure_installed()
    return tuple(AlgorithmInfo(*entry) for entry in _core.algorithms())


def check_requirement(requirement: str) -> None:
    """Refuse a version requirement that does not parse
    (:class:`~einheit.form.errors.SchemaError`): comma-separated clauses like ``>=1.2``, ``<2``,
    ``==1.0.0``, ``^1.2`` (same major, at least 1.2) or ``~1.2`` (same minor), or ``*``."""
    try:
        _core.check_requirement(requirement)
    except ValueError as error:
        raise SchemaError(str(error)) from error


def reference_spec(id: str, version: str | None) -> str:
    """A reference as one string: ``id``, or ``id@requirement`` when it names versions."""
    return id if version is None else f"{id}@{version}"


def split_spec(spec: str) -> tuple[str, str | None]:
    """``(id, requirement)`` from a reference spec."""
    id, at, requirement = spec.partition("@")
    return id, (requirement if at else None)
