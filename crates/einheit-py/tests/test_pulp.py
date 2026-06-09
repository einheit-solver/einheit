"""End-to-end tests for the einheit PuLP backend (``einheit.pulp.EinheitSolver``).

Build a PuLP model, solve it through ``EinheitSolver``, and assert the optimum plus that
primal values load back onto the model's ``LpVariable`` objects — the whole point of the
backend. Also covers status mapping (infeasible / unbounded), the maximize-sense path
(the ``OBJSENSE`` gotcha), and the loud rejection of integer variables (einheit is
LP-only). PuLP is an optional dependency, so skip cleanly if absent.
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


def test_integer_variable_is_rejected_not_silently_relaxed() -> None:
    # einheit is LP-only; an integer variable must raise, not silently solve the
    # relaxation (issue #22). The error names the variable and the fix.
    prob = pulp.LpProblem("integer", pulp.LpMaximize)
    n = pulp.LpVariable("n", lowBound=0, upBound=3, cat="Integer")
    prob += n

    with pytest.raises(ValueError, match="linear programs only"):
        prob.solve(_solver())


def test_solver_reports_available() -> None:
    # The native solver ships in the same wheel, so the backend is always available.
    assert EinheitSolver(msg=False).available() is True
