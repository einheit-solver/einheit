"""End-to-end tests for the einheit PuLP backend (``einheit.pulp.EinheitSolver``).

Build a PuLP model, solve it through ``EinheitSolver``, and assert the optimum plus that
primal values load back onto the model's ``LpVariable`` objects — the whole point of the
backend. Also covers status mapping (infeasible / unbounded), the maximize-sense path
(the ``OBJSENSE`` gotcha), and integer/binary variables solved by branch and bound or, with
``mip=False``, relaxed. PuLP is an optional dependency, so skip cleanly if absent.
"""

from __future__ import annotations

import pytest

pulp = pytest.importorskip("pulp")

from einheit.pulp import EinheitSolver  # noqa: E402

OPT_TOL = 1e-6


def _solver() -> EinheitSolver:
    # msg=False keeps PuLP quiet; the backend itself prints nothing.
    return EinheitSolver(msg=False)


def test_maximize_loads_primals_back_into_model() -> None:
    # max 3x + 2y  s.t.  x + y <= 4,  x + 3y <= 6,  x,y >= 0  -> 12 at (4, 0).
    # The maximize sense exercises the explicit OBJSENSE section (einheit ignores PuLP's
    # default *SENSE: comment and would otherwise minimize to (0, 0)).
    prob = pulp.LpProblem("maximize", pulp.LpMaximize)
    x = pulp.LpVariable("x", lowBound=0)
    y = pulp.LpVariable("y", lowBound=0)
    prob += 3 * x + 2 * y
    prob += x + y <= 4
    prob += x + 3 * y <= 6

    status = prob.solve(_solver())

    assert status == pulp.LpStatusOptimal
    assert prob.status == pulp.LpStatusOptimal
    assert pulp.value(prob.objective) == pytest.approx(12.0, abs=OPT_TOL)
    assert x.varValue == pytest.approx(4.0, abs=OPT_TOL)
    assert y.varValue == pytest.approx(0.0, abs=OPT_TOL)


def test_minimize_with_ge_constraint() -> None:
    # min x + y  s.t.  x + 2y >= 6,  x >= 0,  y >= 0  -> 3 at (0, 3).
    prob = pulp.LpProblem("minimize", pulp.LpMinimize)
    x = pulp.LpVariable("x", lowBound=0)
    y = pulp.LpVariable("y", lowBound=0)
    prob += x + y
    prob += x + 2 * y >= 6

    status = prob.solve(_solver())

    assert status == pulp.LpStatusOptimal
    assert pulp.value(prob.objective) == pytest.approx(3.0, abs=OPT_TOL)


def test_boxed_variables() -> None:
    # min x - 2y  s.t.  x + y <= 3,  0 <= x,y <= 2  -> -4 at (0, 2).
    prob = pulp.LpProblem("boxed", pulp.LpMinimize)
    x = pulp.LpVariable("x", lowBound=0, upBound=2)
    y = pulp.LpVariable("y", lowBound=0, upBound=2)
    prob += x - 2 * y
    prob += x + y <= 3

    prob.solve(_solver())

    assert pulp.value(prob.objective) == pytest.approx(-4.0, abs=OPT_TOL)
    assert y.varValue == pytest.approx(2.0, abs=OPT_TOL)


def test_infeasible_model_reports_infeasible() -> None:
    prob = pulp.LpProblem("infeasible", pulp.LpMinimize)
    x = pulp.LpVariable("x")
    prob += x
    prob += x >= 2
    prob += x <= 1

    status = prob.solve(_solver())

    assert status == pulp.LpStatusInfeasible


def test_unbounded_model_reports_unbounded() -> None:
    prob = pulp.LpProblem("unbounded", pulp.LpMinimize)
    x = pulp.LpVariable("x", lowBound=None, upBound=None)
    prob += x

    status = prob.solve(_solver())

    assert status == pulp.LpStatusUnbounded


def _knapsack():
    # max 5a + 4b + 3c + 2n  s.t.  2a + 3b + c + 2n <= 5.5, a,b,c binary, n integer in [0, 3].
    # Relaxation 34/3; integer optimum 10 (a = c = n = 1, b = 0), checked by enumeration
    # in the test.
    prob = pulp.LpProblem("knapsack", pulp.LpMaximize)
    bins = [pulp.LpVariable(name, cat="Binary") for name in ("a", "b", "c")]
    n = pulp.LpVariable("n", lowBound=0, upBound=3, cat="Integer")
    a, b, c = bins
    prob += 5 * a + 4 * b + 3 * c + 2 * n
    prob += 2 * a + 3 * b + c + 2 * n <= 5.5
    return prob, bins, n


def _enumerated_optimum() -> float:
    best = float("-inf")
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                for n in range(4):
                    if 2 * a + 3 * b + c + 2 * n <= 5.5:
                        best = max(best, 5 * a + 4 * b + 3 * c + 2 * n)
    return best


@pytest.mark.filterwarnings("ignore::einheit.PreviewWarning")
def test_integer_and_binary_variables_are_solved_by_branch_and_bound() -> None:
    prob, bins, n = _knapsack()

    status = prob.solve(_solver())

    assert status == pulp.LpStatusOptimal
    assert pulp.value(prob.objective) == pytest.approx(_enumerated_optimum(), abs=OPT_TOL)
    for var in [*bins, n]:
        value = var.varValue
        assert value is not None and value == round(value), var.name
    assert all(v.varValue in (0, 1) for v in bins)


@pytest.mark.filterwarnings("ignore::einheit.PreviewWarning")
def test_the_solver_options_reach_the_search() -> None:
    # One racer and the solver's time limit and gap: the search runs with them and still proves
    # the optimum on a model this small.
    prob, _, _ = _knapsack()

    status = prob.solve(EinheitSolver(msg=False, timeLimit=30, gapRel=0.0, threads=1))

    assert status == pulp.LpStatusOptimal
    assert pulp.value(prob.objective) == pytest.approx(_enumerated_optimum(), abs=OPT_TOL)


def test_mip_false_solves_the_relaxation() -> None:
    prob, _, _ = _knapsack()

    status = prob.solve(EinheitSolver(msg=False, mip=False))

    assert status == pulp.LpStatusOptimal
    assert pulp.value(prob.objective) > _enumerated_optimum() + 0.5


def test_solver_reports_available() -> None:
    # The native solver ships in the same wheel, so the backend is always available.
    assert EinheitSolver(msg=False).available() is True
