"""Python plugins for einheit, through pluggy.

A plugin is a Python object (usually a module) that implements any of the hooks below, marked with
:data:`hookimpl`. Plugins are found through the ``einheit`` entry-point group, so installing a
package that declares one makes it available::

    # pyproject.toml of the plugin package
    [project.entry-points.einheit]
    my-analytics = "my_analytics.plugin"

A solve runs only the plugins it names::

    import einheit
    from einheit.plugins import solve

    sol = solve(lp, plugins=["my-analytics"])

The hooks mirror the Rust ``Observer`` and ``Controller`` methods. ``einheit_on_progress`` and
``einheit_poll`` are called at every refactorization of a running phase and at each phase end,
never per pivot; ``einheit_on_solve_start`` and ``einheit_on_solve_end`` once each. A solve with no
plugins named takes no callback at all.

Requires ``pluggy`` (``pip install einheit[plugins]``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pluggy

from einheit._einheit import Lp, Progress, Solution
from einheit._einheit import solve as _native_solve

PROJECT = "einheit"
"""The pluggy project name, which is also the entry-point group plugins are found through."""

hookspec = pluggy.HookspecMarker(PROJECT)
hookimpl = pluggy.HookimplMarker(PROJECT)
"""Mark a plugin's function as an implementation of one of the hooks below."""


class EinheitSpec:
    """The hooks a plugin may implement."""

    @hookspec
    def einheit_on_solve_start(self, info: dict[str, Any]) -> None:
        """A solve begins. ``info`` has ``backend``, ``rows``, ``cols`` and ``nonzeros``."""

    @hookspec
    def einheit_on_progress(self, progress: Progress) -> None:
        """A progress report. Read only: a solve takes the same path with or without it."""

    @hookspec
    def einheit_poll(self, progress: Progress) -> bool | None:
        """Return ``True`` to stop the solve. It then ends as a time limit would, with
        ``stop_reason == "stopped"`` and ``stopped_by`` naming this plugin."""

    @hookspec
    def einheit_on_solve_end(self, solution: Solution) -> None:
        """A solve ended with ``solution``."""


def manager(*, load_entry_points: bool = True) -> pluggy.PluginManager:
    """A plugin manager with the einheit hooks and, by default, every installed plugin."""
    pm = pluggy.PluginManager(PROJECT)
    pm.add_hookspecs(EinheitSpec)
    if load_entry_points:
        pm.load_setuptools_entrypoints(PROJECT)
    return pm


class _Bridge:
    """The object the native solve calls: ``on_progress`` and ``poll`` fan out to the selected
    plugins, in the order they were named.

    The hooks are called on each selected plugin directly rather than through ``pm.hook``, so a
    solve runs only the plugins it names, in that order, and a stop is attributed to the plugin
    that asked. pluggy still validates every plugin's hooks against :class:`EinheitSpec` when it
    is registered."""

    def __init__(self, plugins: list[tuple[str, object]]) -> None:
        self._plugins = plugins

    def on_progress(self, progress: Progress) -> None:
        for _, plugin in self._plugins:
            hook = getattr(plugin, "einheit_on_progress", None)
            if hook is not None:
                hook(progress=progress)

    def poll(self, progress: Progress) -> str | None:
        for name, plugin in self._plugins:
            hook = getattr(plugin, "einheit_poll", None)
            if hook is not None and hook(progress=progress):
                return name
        return None


def _selected(pm: pluggy.PluginManager, names: Iterable[str]) -> list[tuple[str, object]]:
    registered = {name: plugin for name, plugin in pm.list_name_plugin() if name is not None}
    out: list[tuple[str, object]] = []
    for name in names:
        plugin = registered.get(name)
        if plugin is None:
            available = ", ".join(sorted(registered)) or "none"
            raise ValueError(f"no einheit plugin is named {name!r}; installed: {available}")
        out.append((name, plugin))
    return out


def solve(
    lp: Lp,
    *,
    plugins: Iterable[str] = (),
    plugin_manager: pluggy.PluginManager | None = None,
    **options: Any,
) -> Solution:
    """Solve ``lp`` with the named plugins, and ``options`` as :func:`einheit.solve` takes them.

    ``plugins`` names installed plugins (their entry-point names), or plugins registered on
    ``plugin_manager`` with a name. They run in the order given. An unknown name raises
    ``ValueError`` before the solve.
    """
    selected = _selected(plugin_manager or manager(), plugins)
    if not selected:
        return _native_solve(lp, **options)
    info = {
        "backend": "einheit.simplex",
        "rows": lp.num_rows,
        "cols": lp.num_cols,
        "nonzeros": lp.nnz,
    }
    for _, plugin in selected:
        hook = getattr(plugin, "einheit_on_solve_start", None)
        if hook is not None:
            hook(info=info)
    solution = _native_solve(lp, callbacks=_Bridge(selected), **options)
    for _, plugin in selected:
        hook = getattr(plugin, "einheit_on_solve_end", None)
        if hook is not None:
            hook(solution=solution)
    return solution


__all__ = ["EinheitSpec", "hookimpl", "hookspec", "manager", "solve"]
