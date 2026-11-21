"""Tests for ``einheit.LpReopt`` — the persistent warm-start handle.

``reoptimize`` is stateless: every call rebuilds the solver's internal form and cold-factorizes
the restored basis. ``LpReopt`` keeps one solver alive across calls, so a child warm-started from
the basis the handle already holds — a plunge from the node it just solved — skips both. The
load-bearing assertions: the handle agrees with ``reoptimize`` on every node, and on such a child
it reports ``refactorizations == 0`` where the stateless entry reports at least one.
"""

from __future__ import annotations

import math

import pytest

import einheit

OPT_TOL = 1e-9


def _staircase(n: int = 60) -> einheit.Model:
    b = einheit.ModelBuilder("staircase")
    xs = [b.add_var(f"x{j}", -1.0, 0.0, 1.0) for j in range(n)]
    for j in range(n - 1):
        b.add_constraint(f"c{j}", [(xs[j], 1.0), (xs[j + 1], 1.0)], -math.inf, 1.0)
    return b.build()


def test_a_plunge_on_the_handle_matches_reoptimize_and_skips_the_factorize() -> None:
    lp = _staircase()
    root = einheit.solve(lp, driver="dual", presolve=False)
    assert root.is_optimal
    handle = einheit.LpReopt(lp)
    assert not handle.is_warm

    changes = [(0, 0.0, 0.0)]
    h1 = handle.reoptimize(root.basis, changes)
    s1 = einheit.reoptimize(lp, root.basis, changes)
    assert h1.is_optimal and s1.is_optimal
    assert abs(h1.objective - s1.objective) < OPT_TOL
    assert handle.is_warm
    assert h1.refactorizations >= 1  # the first call builds and factorizes

    changes = [(0, 0.0, 0.0), (2, 0.0, 0.0)]
    h2 = handle.reoptimize(h1.basis, changes)
    s2 = einheit.reoptimize(lp, h1.basis, changes)
    assert h2.is_optimal and s2.is_optimal
    assert abs(h2.objective - s2.objective) < OPT_TOL
    assert h2.basis == s2.basis
    assert h2.refactorizations == 0, "the handle's own basis needs no factorize"
    assert s2.refactorizations >= 1, "the stateless entry factorizes every call"


def test_node_bounds_never_leak_into_the_next_call() -> None:
    lp = _staircase()
    root = einheit.solve(lp, driver="dual", presolve=False)
    handle = einheit.LpReopt(lp)
    tight = handle.reoptimize(root.basis, [(0, 0.0, 0.0), (2, 0.0, 0.0)])
    back = handle.reoptimize(tight.basis, [])
    assert back.is_optimal
    assert abs(back.objective - root.objective) < OPT_TOL


def test_clear_drops_the_held_solver() -> None:
    lp = _staircase()
    root = einheit.solve(lp, driver="dual", presolve=False)
    handle = einheit.LpReopt(lp)
    handle.reoptimize(root.basis, [(0, 0.0, 0.0)])
    assert handle.is_warm
    handle.clear()
    assert not handle.is_warm


def test_the_same_argument_checks_as_reoptimize() -> None:
    lp = _staircase()
    root = einheit.solve(lp, driver="dual", presolve=False)
    handle = einheit.LpReopt(lp)
    with pytest.raises(ValueError, match="basis must have one entry"):
        handle.reoptimize(root.basis[:-1], [])
    with pytest.raises(ValueError, match="out of range"):
        handle.reoptimize(root.basis, [(lp.num_cols, 0.0, 0.0)])
