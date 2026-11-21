"""Tests for ``einheit.LpReopt`` — the persistent warm-start handle.

``reoptimize`` is stateless: every call rebuilds the solver's internal form and cold-factorizes
the restored basis. ``LpReopt`` keeps one solver alive across calls, so a child warm-started from
the basis the handle already holds — a plunge from the node it just solved — skips both. The
load-bearing assertions: the handle agrees with ``reoptimize`` on every node, and on such a child
it reports ``refactorizations == 0`` where the stateless entry reports at least one.
"""

from __future__ import annotations

import math
import random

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


def _tall(seed: int, n: int = 25, m: int = 800) -> einheit.Model:
    """A random tall LP (`m` rows of at most `n` columns): its LP dual has the smaller basis."""
    rng = random.Random(seed)
    b = einheit.ModelBuilder(f"tall{seed}")
    xs = [b.add_var(f"x{j}", -rng.uniform(1, 10), 0.0, math.inf) for j in range(n)]
    for i in range(m):
        terms = [(x, rng.uniform(0.1, 5.0)) for x in xs if rng.random() < 0.3]
        if terms:
            b.add_constraint(f"r{i}", terms, -math.inf, rng.uniform(5, 40))
    return b.build()


def _up_branch(root: einheit.Solution) -> list[tuple[int, float, float]]:
    j = next(k for k, v in enumerate(root.x) if 1e-6 < v % 1 < 1 - 1e-6)
    return [(j, float(math.floor(root.x[j])) + 1.0, math.inf)]


def test_a_presolve_off_solve_reports_its_edge_weights_and_presolve_hides_them() -> None:
    lp = _tall(0)
    root = einheit.solve(lp, presolve=False)
    assert root.dse_weights is not None
    assert len(root.dse_weights) == len(root.basic_vars) == lp.num_rows
    assert all(0 <= v < lp.num_cols + lp.num_rows for v in root.basic_vars)
    presolved = einheit.solve(lp, presolve=True)
    assert presolved.dse_weights is None
    assert presolved.basic_vars == []


def test_root_edge_weights_seed_the_small_basis_child_on_steepest_edge() -> None:
    # Seed 0: with the root's weights replaced by a spread of 1e-4..1e4 the small-basis child,
    # pricing on the steepest-edge mirror, takes another pivot path to the same optimum.
    lp = _tall(0)
    root = einheit.solve(lp, presolve=False)
    assert root.dse_weights is not None
    change = _up_branch(root)
    spread = random.Random(0)
    weights = [10 ** spread.uniform(-4, 4) for _ in root.dse_weights]
    children = []
    for seeded in (False, True):
        h = einheit.LpReopt(lp)
        h.set_root_pivots(root.iterations)
        if seeded:
            h.set_root_edge_weights(weights, root.basic_vars)
        children.append(h.reoptimize(root.basis, change, dual_form="on", dual_steepest_edge=True))
    unit, seeded = children
    assert unit.reopt_form == seeded.reopt_form == "dual"
    assert unit.status == seeded.status == "optimal"
    assert math.isclose(unit.objective, seeded.objective, rel_tol=1e-9, abs_tol=1e-9)
    assert unit.iterations != seeded.iterations, (unit.iterations, seeded.iterations)


def test_the_root_weights_are_checked() -> None:
    lp = _tall(0)
    root = einheit.solve(lp, presolve=False)
    assert root.dse_weights is not None
    h = einheit.LpReopt(lp)
    with pytest.raises(ValueError, match="same length"):
        h.set_root_edge_weights(root.dse_weights[:-1], root.basic_vars)
    with pytest.raises(ValueError, match="out of range"):
        h.set_root_edge_weights([1.0], [lp.num_cols + lp.num_rows])
    with pytest.raises(ValueError, match="finite"):
        h.set_root_edge_weights([-1.0], [0])
    with pytest.raises(ValueError, match="dual_form"):
        h.reoptimize(root.basis, _up_branch(root), dual_form="sometimes")


def test_a_warm_child_reports_its_form_and_the_race() -> None:
    lp = _tall(0)
    root = einheit.solve(lp, presolve=False)
    change = _up_branch(root)
    # The default route races both forms on a tall model's first child.
    h = einheit.LpReopt(lp)
    first = h.reoptimize(root.basis, change)
    assert first.reopt_form in ("primal", "dual")
    assert first.reopt_race is not None
    assert first.reopt_race_work is not None
    second = h.reoptimize(first.basis, change)
    assert second.reopt_race is None and second.reopt_race_work is None
    # Forced forms say which ran, and race nothing.
    for form in ("on", "off"):
        child = einheit.LpReopt(lp).reoptimize(root.basis, change, dual_form=form)
        assert child.reopt_form == ("dual" if form == "on" else "primal")
        assert child.reopt_race is None
    # A cold solve and `reoptimize` carry no form.
    assert root.reopt_form is None
    assert einheit.reoptimize(lp, root.basis, change).reopt_form is None
