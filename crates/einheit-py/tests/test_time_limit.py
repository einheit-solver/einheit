"""Tests for the wall deadline on ``einheit.solve`` / ``einheit.reoptimize``.

The deadline is a guard rail for a caller measuring node throughput: a solve that will not converge
must fail fast rather than grind toward the million-iteration cap. What makes it usable is
``Solution.stop_reason`` — a deadline and an iteration cap BOTH report ``status ==
"iteration_limit"``, so without the reason a caller cannot tell a limit it set from a solve that
genuinely would not converge, which is the whole question it set the limit to answer.
"""

from __future__ import annotations

import math

import pytest

import einheit


def _staircase(n: int = 60) -> einheit.Lp:
    """A model whose solve takes real pivots, so a deadline has something to interrupt."""
    b = einheit.LpBuilder("staircase")
    xs = [b.add_var(f"x{j}", -1.0, 0.0, 1.0) for j in range(n)]
    for j in range(n - 1):
        b.add_constraint(f"c{j}", [(xs[j], 1.0), (xs[j + 1], 1.0)], -math.inf, 1.0)
    return b.build()


def test_a_solve_that_finishes_reports_that_it_concluded() -> None:
    """The baseline the other assertions are read against: an ordinary solve is not 'stopped'."""
    sol = einheit.solve(_staircase(), driver="dual", presolve=False)
    assert sol.is_optimal
    assert sol.stop_reason == "concluded"


def test_an_expired_deadline_stops_the_solve_and_says_so() -> None:
    """A deadline already past at the first check exits immediately, and names itself.

    ``status`` is ``"iteration_limit"`` — the same 'resource cap hit, no answer' contract the
    iteration cap uses, never a false Optimal. ``stop_reason`` is what distinguishes them.
    """
    sol = einheit.solve(_staircase(), driver="dual", presolve=False, time_limit=1e-9)
    assert sol.status == "iteration_limit"
    assert sol.stop_reason == "time_limit"
    assert not sol.is_optimal


def test_a_deadline_and_an_iteration_cap_are_told_apart_by_stop_reason() -> None:
    """The distinction the field exists for: identical status, different cause."""
    capped = einheit.solve(_staircase(), driver="dual", presolve=False, max_iters=1)
    timed = einheit.solve(_staircase(), driver="dual", presolve=False, time_limit=1e-9)
    assert capped.status == timed.status == "iteration_limit"
    assert capped.stop_reason == "iteration_cap"
    assert timed.stop_reason == "time_limit"


def test_a_warm_resolve_takes_the_same_deadline() -> None:
    """`reoptimize` is the entry a branch-and-bound takes on every branch, so it is the one that
    most needs bounding — a child that will not converge must not hold the search."""
    lp = _staircase()
    parent = einheit.solve(lp, driver="dual", presolve=False)
    assert parent.is_optimal
    sol = einheit.reoptimize(lp, parent.basis, [(0, 1.0, 1.0)], time_limit=1e-9)
    assert sol.status == "iteration_limit"
    assert sol.stop_reason == "time_limit"


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_a_nonsense_deadline_is_refused_rather_than_ignored(bad: float) -> None:
    """Rejected, not clamped. A caller passing 0.0 or NaN has a bug upstream, and reading it as 'no
    limit' would hand an UNBOUNDED solve to code that explicitly asked for a bounded one."""
    with pytest.raises(ValueError, match="time_limit"):
        einheit.solve(_staircase(), time_limit=bad)


def test_no_deadline_is_still_the_default() -> None:
    """Omitting the argument must not start bounding solves that never asked to be bounded."""
    sol = einheit.solve(_staircase(), driver="dual", presolve=False)
    assert sol.is_optimal and sol.stop_reason == "concluded"
