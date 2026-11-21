"""A problem: a model bound for the solver its request names, and solved by ``einheit.solve`` as an
``Model`` is — the request, its settings, a solver einheit does not have, and the relaxation."""

from __future__ import annotations

import random

import pytest

import einheit
from einheit.form import DataGapError, Model, Problem, Solution, TypeMismatchError, problem
from einheit.form.library import Implication, Knapsack


def _knapsack() -> tuple[Model, dict[str, object]]:
    m = Model()
    k = m.add(Knapsack(), name="k")
    m.maximize(k.total)
    data = {f"k.{key}": v for key, v in Knapsack.sample(random.Random(2)).items()}
    return m, data


def _implication() -> Model:
    """``b = 1 ⇒ x - y ≥ 4`` with no bound: only a solver enforcing indicators may realize it."""
    m = Model()
    b = m.var("b", ub=1.0, vtype="bin")
    x, y = m.var("x"), m.var("y")
    m.add(Implication(lhs=b, rhs=x - y >= 4), name="imp")
    m.maximize(10 * b - x - y)
    return m


def test_einheit_solve_takes_a_problem_and_returns_a_form_solution() -> None:
    m, data = _knapsack()
    p = problem(m, data)
    assert isinstance(p, Problem)
    assert (p.solver, p.required, p.version) == ("einheit.mip", False, None)
    solution = einheit.solve(p)
    assert isinstance(solution, Solution)
    assert solution.status == "optimal"
    # The model method binds the same problem.
    assert einheit.solve(m.problem(data)).objective == pytest.approx(solution.objective)


def test_a_problem_reports_its_picks() -> None:
    p = problem(_implication(), {})
    assert [(pick.instance, pick.formulation) for pick in p.picks] == [("imp", "native")]


def test_the_lp_solver_binds_no_indicator_and_solves_the_relaxation() -> None:
    # einheit.lp enforces no indicator, so the native formulation is not eligible and the
    # implication, which has no bound, has no formulation left.
    with pytest.raises(DataGapError, match="no formulation of imp is eligible"):
        problem(_implication(), {}, solver="einheit.lp")
    m, data = _knapsack()
    integral = einheit.solve(problem(m, data))
    relaxed = einheit.solve(problem(m, data, solver="einheit.lp"))
    assert relaxed.status == "optimal"
    assert relaxed.objective is not None and integral.objective is not None
    assert relaxed.objective >= integral.objective - 1e-6
    assert any("linear relaxation" in note for note in relaxed.notes)


def test_a_preferred_solver_einheit_lacks_is_stood_in_for_and_said() -> None:
    m, data = _knapsack()
    solution = einheit.solve(problem(m, data, solver="acme.decompose"))
    assert solution.status == "optimal"
    assert any("acme.decompose" in n and "einheit.mip solved it" in n for n in solution.notes)


def test_a_required_solver_einheit_lacks_solves_nothing() -> None:
    m, data = _knapsack()
    solution = einheit.solve(problem(m, data, solver="acme.decompose", required=True))
    assert solution.status == "unsupported"
    assert solution.objective is None
    assert not solution.values
    assert any("required" in n for n in solution.notes)


def test_a_setting_the_solver_does_not_read_is_refused_at_bind() -> None:
    m, data = _knapsack()
    with pytest.raises(TypeMismatchError, match="no setting depth"):
        problem(m, data, settings={"depth": 3})
    with pytest.raises(TypeMismatchError, match="takes true or false"):
        problem(m, data, settings={"cuts": 1})
    with pytest.raises(ValueError, match="takes a bool"):
        problem(m, data, settings={"cuts": [True]})  # pyright: ignore[reportArgumentType]


def test_cuts_off_is_a_setting() -> None:
    m, data = _knapsack()
    with_cuts = einheit.solve(problem(m, data))
    without = einheit.solve(problem(m, data, settings={"cuts": False}))
    assert without.objective == pytest.approx(with_cuts.objective)
    assert without.cuts == 0


def test_options_for_an_lp_are_refused_for_a_problem() -> None:
    m, data = _knapsack()
    with pytest.raises(TypeError, match="mip_gap do not apply"):
        einheit.solve(problem(m, data), mip_gap=1e-4)  # pyright: ignore[reportArgumentType, reportCallIssue]


def test_relax_solves_the_relaxation_of_any_problem() -> None:
    m, data = _knapsack()
    relaxed = einheit.solve(problem(m, data), relax=True)
    lp = einheit.solve(problem(m, data, solver="einheit.lp"))
    assert relaxed.objective == pytest.approx(lp.objective)
