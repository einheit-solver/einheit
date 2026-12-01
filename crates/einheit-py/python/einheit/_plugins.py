"""Installed plugins, and the plugins a solve can name.

A plugin is a shared library that einheit loads; Python never supplies a plugin's code. A plugin
is installed into the user plugin folder with ``cargo einheit install <crate>``, and a solve names
its parts with no path. The folder is ``$EINHEIT_HOME/plugins`` when ``EINHEIT_HOME`` is set, and
``einheit/plugins`` in the platform's data directory otherwise.

A library is loaded when a solve names its plugin, or when :func:`plugins` lists every plugin. A
library in the folder that cannot be loaded is skipped with a :class:`PluginWarning`; a solve that
names it raises :class:`PluginError`. :func:`load_plugin` loads a library by path, and
:func:`configure_plugins` leaves installed plugins out.

The plugin list of the project file that applies in the current directory (``einheit.toml``, or
``[tool.einheit]`` in ``pyproject.toml``) is checked against what is installed; its solver
settings are never read, since a script's settings come from its code.
"""

from __future__ import annotations

import os
import threading
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, overload

from einheit._einheit import (
    Model,
    Solution,
    _check_project,
    _installed_plugins,
    _load_plugin,
    _plugins,
)
from einheit._einheit import solve as _native_solve

if TYPE_CHECKING:
    from einheit.form.problem import Problem
    from einheit.form.solve import Solution as FormSolution

_lock = threading.Lock()
_disabled: frozenset[str] = frozenset()
_discover = True
_tried: set[str] = set()
"""The installed libraries already loaded or skipped, by path."""
_project_checked = False


class PluginError(RuntimeError):
    """A plugin a solve names cannot be loaded, or the project file's plugin list is not met."""


class PluginWarning(UserWarning):
    """An installed plugin library that no solve named could not be loaded, and was skipped."""


class PreviewWarning(UserWarning):
    """Issued once per process, at the first MIP solve: MILP is a preview.

    Its interfaces and defaults may change between releases. Silence it with
    ``warnings.filterwarnings("ignore", category=einheit.PreviewWarning)``.
    """


_preview_warned = False


def _warn_preview() -> None:
    global _preview_warned
    with _lock:
        if _preview_warned:
            return
        _preview_warned = True
    warnings.warn(
        "einheit: MILP is a preview — interfaces and defaults may change.",
        PreviewWarning,
        stacklevel=3,
    )


@dataclass(frozen=True)
class Setting:
    """One setting a plugin declares."""

    key: str
    kind: str
    """``"bool"``, ``"int"``, ``"float"``, ``"str"`` or ``"choice"``."""
    default: bool | int | float | str | None
    help: str
    choices: tuple[str, ...] = ()
    """The accepted values of a ``"choice"`` setting."""


@dataclass(frozen=True)
class ItemInfo:
    """One part of a plugin: its qualified name, its kind and its settings."""

    name: str
    """The qualified name, ``"<plugin>.<item>"``."""
    kind: str
    """``"lp-backend"``, ``"observer"``, ``"controller"``, ``"dual-pricer"``, ``"primal-pricer"``,
    ``"ratio-test"``, ``"mip-brancher"``, ``"mip-heuristic"``, ``"mip-separator"`` or
    ``"mip-lazy"``."""
    settings: tuple[Setting, ...]


@dataclass(frozen=True)
class PluginInfo:
    """A loaded plugin: its name, version and items."""

    name: str
    version: str
    items: tuple[ItemInfo, ...]

    def _of(self, kind: str) -> tuple[str, ...]:
        return tuple(i.name for i in self.items if i.kind == kind)

    @property
    def backends(self) -> tuple[str, ...]:
        """The qualified names of the plugin's LP backends."""
        return self._of("lp-backend")

    @property
    def observers(self) -> tuple[str, ...]:
        """The qualified names of the plugin's observers."""
        return self._of("observer")

    @property
    def controllers(self) -> tuple[str, ...]:
        """The qualified names of the plugin's controllers."""
        return self._of("controller")

    @property
    def dual_pricers(self) -> tuple[str, ...]:
        """The qualified names of the plugin's dual pricers."""
        return self._of("dual-pricer")

    @property
    def primal_pricers(self) -> tuple[str, ...]:
        """The qualified names of the plugin's primal pricers."""
        return self._of("primal-pricer")

    @property
    def ratio_tests(self) -> tuple[str, ...]:
        """The qualified names of the plugin's ratio tests."""
        return self._of("ratio-test")

    @property
    def branchers(self) -> tuple[str, ...]:
        """The qualified names of the plugin's MIP branching rules."""
        return self._of("mip-brancher")

    @property
    def heuristics(self) -> tuple[str, ...]:
        """The qualified names of the plugin's MIP primal heuristics."""
        return self._of("mip-heuristic")

    @property
    def separators(self) -> tuple[str, ...]:
        """The qualified names of the plugin's MIP cut separators."""
        return self._of("mip-separator")

    @property
    def lazy(self) -> tuple[str, ...]:
        """The qualified names of the plugin's MIP lazy-constraint checks."""
        return self._of("mip-lazy")


def configure_plugins(
    *, disable: Iterable[str] | None = None, discover: bool | None = None
) -> None:
    """Leave installed plugins out of every later solve: ``disable`` names plugins never loaded
    from the user plugin folder, and ``discover=False`` reads no folder at all, so only the
    libraries :func:`load_plugin` names are used. A plugin already loaded stays loaded."""
    global _disabled, _discover
    with _lock:
        if disable is not None:
            _disabled = frozenset(disable)
        if discover is not None:
            _discover = discover


def load_plugin(path: str | os.PathLike[str]) -> tuple[str, str]:
    """Load the plugin library at ``path`` and return its plugin's name and version. Loading a
    library runs its code: load only plugins you trust.

    Raises :class:`PluginError` when the library cannot be loaded or its plugin is refused."""
    try:
        return _load_plugin(os.fspath(path))
    except ValueError as e:
        raise PluginError(str(e)) from e


def installed_libraries() -> list[tuple[str | None, str]]:
    """The user plugin folder's plugins as ``(plugin, library)``, without loading any, leaving out
    what :func:`configure_plugins` left out; empty when it turned discovery off. What the folder
    holds but cannot offer is reported as a :class:`PluginWarning`. ``einheit.form`` reads the
    folder through it."""
    if not _discover:
        return []
    found, problems = _installed_plugins()
    for problem in problems:
        warnings.warn(f"einheit: {problem}", PluginWarning, stacklevel=3)
    return [
        (plugin, path)
        for plugin, path, _version in found
        if plugin is None or plugin not in _disabled
    ]


def _builtin_names() -> set[str]:
    """The names of every part loaded so far, einheit's own (unqualified) included."""
    names: set[str] = set()
    for d in _plugins():
        items = d.get("items")
        for i in items if isinstance(items, list) else []:
            if isinstance(i, dict):
                names.add(str(i.get("name")))
    return names


def load_installed(names: Iterable[str] | None = None) -> None:
    """Load the installed plugins ``names`` select: for ``<plugin>.<item>``, that plugin; for a
    name that no loaded plugin has, every installed plugin, since any may have it. With no names,
    every installed plugin. Then check the project file's plugin list, once per process.

    Raises :class:`PluginError` when a plugin a name selects cannot be loaded, or when the project
    file requires a plugin that is missing or at another version. Any other installed library that
    cannot be loaded is skipped with a :class:`PluginWarning`."""
    global _project_checked
    with _lock:
        if _discover:
            found, problems = _installed_plugins()
            for problem in problems:
                if problem not in _tried:
                    _tried.add(problem)
                    warnings.warn(f"einheit: {problem}", PluginWarning, stacklevel=3)
            wanted: set[str] | None = None
            if names is not None:
                wanted = set()
                # einheit's own primal ratio tests are named outside the registry.
                known = _builtin_names() | {"harris", "standard"}
                for name in names:
                    plugin, dot, _ = name.partition(".")
                    if dot:
                        wanted.add(plugin)
                    elif name not in known:
                        wanted = None
                        break
            for plugin, path, _version in found:
                if path in _tried or (plugin is not None and plugin in _disabled):
                    continue
                if wanted is not None and plugin not in wanted and plugin is not None:
                    continue
                _tried.add(path)
                try:
                    _ = _load_plugin(path)
                except ValueError as e:
                    if wanted is not None and plugin in wanted:
                        raise PluginError(str(e)) from e
                    warnings.warn(
                        f"einheit: the installed plugin library {path!r} is skipped: {e}",
                        PluginWarning,
                        stacklevel=3,
                    )
        if not _project_checked:
            why = _check_project()
            if why is not None:
                raise PluginError(why)
            _project_checked = True


def _strings(value: object) -> tuple[str, ...]:
    return tuple(str(v) for v in value) if isinstance(value, (list, tuple)) else ()


def _settings(raw: object) -> tuple[Setting, ...]:
    settings: list[Setting] = []
    for s in raw if isinstance(raw, list) else []:
        if not isinstance(s, dict):
            continue
        default = s.get("default")
        settings.append(
            Setting(
                key=str(s.get("key")),
                kind=str(s.get("kind")),
                default=default if isinstance(default, (bool, int, float, str)) else None,
                help=str(s.get("help")),
                choices=_strings(s.get("choices")),
            )
        )
    return tuple(settings)


def plugins() -> list[PluginInfo]:
    """Every loaded plugin, einheit's own first, after loading every installed plugin."""
    load_installed()
    found: list[PluginInfo] = []
    for d in _plugins():
        raw_items = d.get("items")
        items = tuple(
            ItemInfo(
                name=str(i.get("name")),
                kind=str(i.get("kind")),
                settings=_settings(i.get("settings")),
            )
            for i in (raw_items if isinstance(raw_items, list) else [])
            if isinstance(i, dict)
        )
        found.append(PluginInfo(name=str(d["name"]), version=str(d["version"]), items=items))
    return found


@overload
def solve(
    lp: Model,
    *,
    max_iters: int | None = None,
    time_limit: float | None = None,
    driver: str | None = None,
    presolve: bool | None = None,
    edge_weight: str | None = None,
    backend: str | None = None,
    observers: list[str] | None = None,
    controllers: list[str] | None = None,
    plugin_settings: dict[str, dict[str, bool | int | float | str]] | None = None,
    dual_pricer: str | None = None,
    primal_pricer: str | None = None,
    ratio_test: str | None = None,
    relax: bool = False,
    node_limit: int | None = None,
    mip_gap: float | None = None,
    workers: int | None = None,
    racers: int | float | str | None = None,
    heuristic_workers: int | float | str | None = None,
    jumpers: int | float | str | None = None,
    brancher: str | None = None,
    heuristics: list[str] | None = None,
    separators: list[str] | None = None,
    lazy: list[str] | None = None,
) -> Solution: ...


@overload
def solve(
    lp: Problem,
    *,
    time_limit: float | None = None,
    relax: bool = False,
) -> FormSolution: ...


def solve(
    lp: Model | Problem,
    *,
    max_iters: int | None = None,
    time_limit: float | None = None,
    driver: str | None = None,
    presolve: bool | None = None,
    edge_weight: str | None = None,
    backend: str | None = None,
    observers: list[str] | None = None,
    controllers: list[str] | None = None,
    plugin_settings: dict[str, dict[str, bool | int | float | str]] | None = None,
    dual_pricer: str | None = None,
    primal_pricer: str | None = None,
    ratio_test: str | None = None,
    relax: bool = False,
    node_limit: int | None = None,
    mip_gap: float | None = None,
    workers: int | None = None,
    racers: int | float | str | None = None,
    heuristic_workers: int | float | str | None = None,
    jumpers: int | float | str | None = None,
    brancher: str | None = None,
    heuristics: list[str] | None = None,
    separators: list[str] | None = None,
    lazy: list[str] | None = None,
) -> Solution | FormSolution:
    """Solve ``lp``; see :func:`einheit._einheit.solve` for every argument.

    ``lp`` may also be an einheit_form problem (:func:`einheit.form.problem`): it is solved by the
    solver its request names, with its loops, and the result is an
    :class:`einheit.form.Solution`. Only ``time_limit`` and ``relax`` apply to a problem; the
    solver's own settings are the problem's. A limit, a failed algorithm and a required solver
    einheit does not have are statuses, with the reason in the solution's notes.

    A model with integer or binary columns is solved by branch and bound unless ``relax`` is
    true; the first such solve in a process issues a :class:`PreviewWarning`. A solve that names
    a plugin part (``backend``, ``observers``, ``controllers``, ``dual_pricer``,
    ``primal_pricer``, ``ratio_test``, ``brancher``, ``heuristics``, ``separators``, ``lazy`` or
    ``plugin_settings``) loads the installed plugins
    those names select first.
    """
    named = [
        *([backend] if backend is not None else []),
        *(observers or []),
        *(controllers or []),
        *(plugin_settings or {}),
        *([dual_pricer] if dual_pricer else []),
        *([primal_pricer] if primal_pricer else []),
        *([ratio_test] if ratio_test else []),
        *([brancher] if brancher is not None else []),
        *(heuristics or []),
        *(separators or []),
        *(lazy or []),
    ]
    if named:
        load_installed(named)
    if not isinstance(lp, Model):
        from einheit.form.problem import Problem

        if not isinstance(lp, Problem):
            raise TypeError(f"einheit.solve takes a Model or an einheit.form Problem, not {lp!r}")
        given = {
            "max_iters": max_iters,
            "driver": driver,
            "presolve": presolve,
            "edge_weight": edge_weight,
            "backend": backend,
            "observers": observers,
            "controllers": controllers,
            "plugin_settings": plugin_settings,
            "dual_pricer": dual_pricer,
            "primal_pricer": primal_pricer,
            "ratio_test": ratio_test,
            "node_limit": node_limit,
            "mip_gap": mip_gap,
            "workers": workers,
            "racers": racers,
            "heuristic_workers": heuristic_workers,
            "jumpers": jumpers,
            "brancher": brancher,
            "heuristics": heuristics,
            "separators": separators,
            "lazy": lazy,
        }
        named = sorted(k for k, v in given.items() if v is not None)
        if named:
            raise TypeError(
                f"{', '.join(named)} do not apply to an einheit.form problem; only time_limit and "
                "relax do, and the solver's settings are the problem's"
            )
        if not relax:
            _warn_preview()
        return lp._einheit_solve(time_limit=time_limit, relax=relax)  # pyright: ignore[reportPrivateUsage]
    if lp.has_integer_vars and not relax:
        _warn_preview()
    return _native_solve(
        lp,
        max_iters=max_iters,
        time_limit=time_limit,
        driver=driver,
        presolve=presolve,
        edge_weight=edge_weight,
        backend=backend,
        observers=observers,
        controllers=controllers,
        plugin_settings=plugin_settings,
        dual_pricer=dual_pricer,
        primal_pricer=primal_pricer,
        ratio_test=ratio_test,
        relax=relax,
        node_limit=node_limit,
        mip_gap=mip_gap,
        workers=workers,
        racers=racers,
        heuristic_workers=heuristic_workers,
        jumpers=jumpers,
        brancher=brancher,
        heuristics=heuristics,
        separators=separators,
        lazy=lazy,
    )
