"""Tests for Python callbacks (``solve(..., callbacks=)``) and pluggy plugins (``einheit.plugins``).

The contract: an observer only reads, so a solve with one takes the same pivots to the same
answer; a controller can only stop the solve, which then reports ``stop_reason == "stopped"`` and
names the controller; an exception in a callback stops the solve and is raised from ``solve``; and
a plugin runs only when a solve names it.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pluggy
import pytest

import einheit
from einheit import plugins


def _staircase(n: int = 60) -> einheit.Lp:
    """A model whose solve takes real pivots and refactorizes, so reports are made."""
    b = einheit.LpBuilder("staircase")
    xs = [b.add_var(f"x{j}", -1.0, 0.0, 1.0) for j in range(n)]
    for j in range(n - 1):
        b.add_constraint(f"c{j}", [(xs[j], 1.0), (xs[j + 1], 1.0)], -math.inf, 1.0)
    return b.build()


OPTS = {"driver": "dual", "presolve": False}


class Recorder:
    def __init__(self) -> None:
        self.reports: list[einheit.Progress] = []

    def on_progress(self, progress: einheit.Progress) -> None:
        self.reports.append(progress)


def test_an_observer_sees_reports_and_changes_nothing() -> None:
    lp = _staircase()
    plain = einheit.solve(lp, **OPTS)
    rec = Recorder()
    watched = einheit.solve(lp, callbacks=rec, **OPTS)
    assert watched.is_optimal
    assert (watched.iterations, watched.objective, watched.x) == (
        plain.iterations,
        plain.objective,
        plain.x,
    )
    assert rec.reports, "no report was made"
    assert rec.reports[-1].event == "phase_end"
    assert rec.reports[-1].iters == watched.iterations
    assert all(a.iters <= b.iters for a, b in zip(rec.reports, rec.reports[1:], strict=False))


def test_poll_stops_the_solve_and_names_the_controller() -> None:
    lp = _staircase()
    full = einheit.solve(lp, **OPTS)
    stopped = einheit.solve(lp, callbacks=SimpleNamespace(poll=lambda p: "budget"), **OPTS)
    assert stopped.status == "iteration_limit"
    assert stopped.stop_reason == "stopped"
    assert stopped.stopped_by == "budget"
    assert stopped.iterations < full.iterations
    true_stop = einheit.solve(lp, callbacks=SimpleNamespace(poll=lambda p: True), **OPTS)
    assert true_stop.stopped_by == "python"


def test_an_exception_in_a_callback_is_raised_from_solve() -> None:
    def boom(progress: einheit.Progress) -> None:
        raise RuntimeError("observer failed")

    with pytest.raises(RuntimeError, match="observer failed"):
        einheit.solve(_staircase(), callbacks=SimpleNamespace(on_progress=boom), **OPTS)


class Analytics:
    """A pluggy plugin implementing every hook."""

    def __init__(self, stop_after: int | None = None) -> None:
        self.events: list[str] = []
        self.stop_after = stop_after

    @plugins.hookimpl
    def einheit_on_solve_start(self, info: dict[str, object]) -> None:
        self.events.append(f"start {info['backend']} {info['rows']}x{info['cols']}")

    @plugins.hookimpl
    def einheit_on_progress(self, progress: einheit.Progress) -> None:
        self.events.append("progress")

    @plugins.hookimpl
    def einheit_poll(self, progress: einheit.Progress) -> bool:
        return self.stop_after is not None and progress.iters >= self.stop_after

    @plugins.hookimpl
    def einheit_on_solve_end(self, solution: einheit.Solution) -> None:
        self.events.append(f"end {solution.status}")


def _manager(**named: object) -> pluggy.PluginManager:
    pm = plugins.manager(load_entry_points=False)
    for name, plugin in named.items():
        pm.register(plugin, name=name)
    return pm


def test_a_named_plugin_sees_the_whole_solve() -> None:
    lp = _staircase()
    analytics = Analytics()
    pm = _manager(analytics=analytics, idle=Analytics())
    sol = plugins.solve(lp, plugins=["analytics"], plugin_manager=pm, **OPTS)
    assert sol.is_optimal
    assert analytics.events[0] == f"start einheit.simplex {lp.num_rows}x{lp.num_cols}"
    assert analytics.events[-1] == "end optimal"
    assert "progress" in analytics.events


def test_only_named_plugins_run() -> None:
    idle = Analytics(stop_after=0)
    pm = _manager(idle=idle)
    sol = plugins.solve(_staircase(), plugin_manager=pm, **OPTS)
    assert sol.is_optimal
    assert idle.events == []


def test_a_plugin_stop_names_the_plugin() -> None:
    # The staircase reports at the end of the dual phase 1 (0 pivots) and then only at its last
    # refactorization, so the stop is asked at the first report to land before the solve ends.
    pm = _manager(budget=Analytics(stop_after=0))
    sol = plugins.solve(_staircase(), plugins=["budget"], plugin_manager=pm, **OPTS)
    assert sol.stop_reason == "stopped"
    assert sol.stopped_by == "budget"


def test_an_unknown_plugin_is_refused_before_the_solve() -> None:
    with pytest.raises(ValueError, match="no einheit plugin is named 'nope'"):
        plugins.solve(_staircase(), plugins=["nope"], plugin_manager=_manager(), **OPTS)


def test_a_hook_that_does_not_match_the_spec_is_refused() -> None:
    class Bad:
        @plugins.hookimpl
        def einheit_on_progress(self, wrong_argument: object) -> None: ...

    pm = plugins.manager(load_entry_points=False)
    with pytest.raises(Exception, match="wrong_argument"):
        pm.register(Bad(), name="bad")
