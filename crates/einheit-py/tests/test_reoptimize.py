"""Tests for ``einheit.reoptimize`` — the dual warm-start entry.

The binding exists so a *Python-side* branch-and-bound can drive the same warm re-solve loop a real
MIP search performs: hand a child node the parent's basis plus the node's bound changes, and the
dual simplex resumes from that basis instead of rebuilding from an all-slack start. Cold-start
benchmarks never exercise this path, and it is the one that predicts MILP performance.

The load-bearing assertion is **non-vacuity**: a warm re-solve must cost materially fewer iterations
than solving the same child cold. A binding that silently fell back to a cold solve would still
return the right answer, so correctness alone cannot tell the two apart.
"""

from __future__ import annotations

import math

import pytest

import einheit

OPT_TOL = 1e-6


def _staircase(n: int = 60) -> einheit.Model:
    """A model whose root solve takes real work, so a warm re-solve has something to save.

    ``max sum x_j`` subject to a chain ``x_j + x_{j+1} <= 1`` and boxes ``0 <= x_j <= 1``.
    """
    b = einheit.ModelBuilder("staircase")
    xs = [b.add_var(f"x{j}", -1.0, 0.0, 1.0) for j in range(n)]  # minimize -sum => maximize sum
    for j in range(n - 1):
        b.add_constraint(f"c{j}", [(xs[j], 1.0), (xs[j + 1], 1.0)], -math.inf, 1.0)
    return b.build()


def test_solution_exposes_a_basis_of_the_right_shape() -> None:
    lp = _staircase()
    sol = einheit.solve(lp, driver="dual", presolve=False)
    assert sol.is_optimal
    # One statement per structural AND logical variable — what reoptimize takes back.
    assert len(sol.basis) == lp.num_cols + lp.num_rows
    assert set(sol.basis) <= {"basic", "lower", "upper", "free"}
    assert sol.refactorizations >= 0
    assert sol.wall_secs > 0.0


def test_warm_resolve_costs_far_fewer_iterations_than_a_cold_solve() -> None:
    """NON-VACUITY: the warm path must actually skip work, not merely agree."""
    lp = _staircase()
    root = einheit.solve(lp, driver="dual", presolve=False)
    assert root.is_optimal

    # Branch: fix one column shut, the shape a dive produces.
    j = 0
    warm = einheit.reoptimize(lp, root.basis, [(j, 0.0, 0.0)])
    assert warm.is_optimal

    # The same child solved COLD, via a model whose bound is baked in.
    b = einheit.ModelBuilder("staircase-child")
    n = lp.num_cols
    xs = [b.add_var(f"x{k}", -1.0, 0.0, 0.0 if k == j else 1.0) for k in range(n)]
    for k in range(n - 1):
        b.add_constraint(f"c{k}", [(xs[k], 1.0), (xs[k + 1], 1.0)], -math.inf, 1.0)
    cold = einheit.solve(b.build(), driver="dual", presolve=False)
    assert cold.is_optimal

    # Same answer...
    assert warm.objective == pytest.approx(cold.objective, abs=OPT_TOL)
    # ...for materially less work. A cold fallback would land at parity here.
    assert warm.iterations < cold.iterations, (
        f"warm re-solve took {warm.iterations} iterations vs {cold.iterations} cold — the warm "
        "path is not skipping any work, which is what this binding exists to do"
    )


def test_reoptimize_rejects_a_malformed_basis() -> None:
    lp = _staircase(10)
    root = einheit.solve(lp, driver="dual", presolve=False)
    with pytest.raises(ValueError, match="basis must have one entry"):
        einheit.reoptimize(lp, root.basis[:-1], [])
    with pytest.raises(ValueError, match="basis entries must be"):
        einheit.reoptimize(lp, ["bogus"] * len(root.basis), [])


def test_reoptimize_rejects_an_out_of_range_column() -> None:
    lp = _staircase(10)
    root = einheit.solve(lp, driver="dual", presolve=False)
    with pytest.raises(ValueError, match="out of range"):
        einheit.reoptimize(lp, root.basis, [(lp.num_cols, 0.0, 1.0)])


def test_infinite_bounds_round_trip() -> None:
    """A node that only relaxes a side must still solve — inf must survive the FFI boundary."""
    lp = _staircase(20)
    root = einheit.solve(lp, driver="dual", presolve=False)
    warm = einheit.reoptimize(lp, root.basis, [(0, -math.inf, math.inf)])
    assert warm.is_optimal
