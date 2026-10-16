"""End-to-end tests for the einheit Pyomo backend (``einheit.pyomo``).

Build a Pyomo model, solve it through ``SolverFactory("einheit")``, and assert the
optimum plus that primal values load back into the model's ``Var`` objects — the whole
point of the backend. Pyomo is an optional dependency, so skip cleanly if absent.
"""

from __future__ import annotations

import pytest

pyo = pytest.importorskip("pyomo.environ")
from pyomo.contrib.solver.common.factory import SolverFactory  # noqa: E402
from pyomo.contrib.solver.common.results import (  # noqa: E402
    Results,
    SolutionStatus,
    TerminationCondition,
)

import einheit.pyomo  # noqa: E402,F401  (registers SolverFactory("einheit"))

OPT_TOL = 1e-6


def _solver():
    return SolverFactory("einheit")


def _load_vars(res: Results) -> None:
    # Results.solution_loader is declared as a config value, so it is dynamically
    # typed; the loader exposes load_vars() at runtime (the Pyomo contract).
    loader: object = res.solution_loader
    loader.load_vars()  # type: ignore[attr-defined]


def test_backend_is_registered() -> None:
    # The import side effect registered the name on the modern SolverFactory.
    assert "einheit" in SolverFactory


def test_solve_loads_primals_back_into_model() -> None:
    # max 3x + 2y  s.t.  x + y <= 4,  x + 3y <= 6,  x,y >= 0  -> 12 at (4, 0).
    m = pyo.ConcreteModel()
    m.x = pyo.Var(domain=pyo.NonNegativeReals)
    m.y = pyo.Var(domain=pyo.NonNegativeReals)
    m.obj = pyo.Objective(expr=3 * m.x + 2 * m.y, sense=pyo.maximize)
    m.c1 = pyo.Constraint(expr=m.x + m.y <= 4)
    m.c2 = pyo.Constraint(expr=m.x + 3 * m.y <= 6)

    res = _solver().solve(m)
    assert res.solution_status == SolutionStatus.optimal
    assert res.termination_condition == TerminationCondition.convergenceCriteriaSatisfied
    assert res.incumbent_objective == pytest.approx(12.0, abs=OPT_TOL)

    _load_vars(res)
    assert pyo.value(m.x) == pytest.approx(4.0, abs=OPT_TOL)
    assert pyo.value(m.y) == pytest.approx(0.0, abs=OPT_TOL)


def test_solve_maps_indexed_variables() -> None:
    # Indexed vars stress the name bridge: MPS labels x(1)/x(2), not x[1]/x[2].
    # min x[1] + x[2]  s.t.  x[1] + x[2] >= 10,  x[1] <= 3  ->  x[1]=3, x[2]=7, obj 10.
    m = pyo.ConcreteModel()
    m.I = pyo.Set(initialize=[1, 2])
    m.x = pyo.Var(m.I, domain=pyo.NonNegativeReals)
    m.x[1].setub(3.0)
    m.obj = pyo.Objective(expr=m.x[1] + m.x[2], sense=pyo.minimize)
    m.c = pyo.Constraint(expr=m.x[1] + m.x[2] >= 10)

    res = _solver().solve(m)
    assert res.solution_status == SolutionStatus.optimal
    assert res.incumbent_objective == pytest.approx(10.0, abs=OPT_TOL)

    _load_vars(res)
    # Assert what is TRUE of every optimum, not one vertex. `x1 + x2 >= 10` with `x1 <= 3` and
    # `x >= 0` has a whole FACE of optima -- any point with `x1 + x2 == 10` and `0 <= x1 <= 3`
    # costs 10. Demanding x1=3, x2=7 pinned a pivot order, so the test failed the moment the solver
    # picked a different (equally optimal) vertex, and it would have kept failing for a reason that
    # is not a defect. What this test is FOR is the name bridge -- MPS labels `x(1)`, Pyomo wants
    # `m.x[1]` -- so it must still catch a value landing on the wrong variable.
    x1, x2 = pyo.value(m.x[1]), pyo.value(m.x[2])
    assert x1 + x2 == pytest.approx(10.0, abs=OPT_TOL), "the constraint must bind at the optimum"
    assert -OPT_TOL <= x1 <= 3.0 + OPT_TOL, "x[1] must respect its own upper bound, not x[2]'s"
    assert x2 >= -OPT_TOL, "x[2] must respect its domain"


def test_infeasible_model_reports_proven_infeasible() -> None:
    # x >= 5 and x <= 1 — no feasible point.
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0, 1))
    m.obj = pyo.Objective(expr=m.x, sense=pyo.minimize)
    m.c = pyo.Constraint(expr=m.x >= 5)

    res = _solver().solve(m)
    assert res.solution_status == SolutionStatus.infeasible
    assert res.termination_condition == TerminationCondition.provenInfeasible


def _integer_model():
    # min x + 2y  s.t.  2x + 2y >= 3.5,  x integer >= 0,  y binary.
    # Relaxation 1.75 (x = 1.75); integer optimum 2: x = 2, y = 0 (x = 1, y = 1 costs 3).
    m = pyo.ConcreteModel()
    m.x = pyo.Var(domain=pyo.NonNegativeIntegers)
    m.y = pyo.Var(domain=pyo.Binary)
    m.obj = pyo.Objective(expr=m.x + 2 * m.y, sense=pyo.minimize)
    m.c = pyo.Constraint(expr=2 * m.x + 2 * m.y >= 3.5)
    return m


@pytest.mark.filterwarnings("ignore::einheit.PreviewWarning")
def test_integer_and_binary_variables_are_solved_by_branch_and_bound() -> None:
    m = _integer_model()

    res = _solver().solve(m, threads=1, time_limit=30)

    assert res.termination_condition == TerminationCondition.convergenceCriteriaSatisfied
    assert res.solution_status == SolutionStatus.optimal
    assert res.incumbent_objective == pytest.approx(2.0, abs=OPT_TOL)
    assert res.objective_bound == pytest.approx(2.0, abs=OPT_TOL)
    _load_vars(res)
    assert pyo.value(m.x) == pytest.approx(2.0, abs=OPT_TOL)
    assert pyo.value(m.y) == pytest.approx(0.0, abs=OPT_TOL)


def test_relax_solves_the_continuous_relaxation() -> None:
    m = _integer_model()

    res = _solver().solve(m, relax=True)

    assert res.solution_status == SolutionStatus.optimal
    assert res.incumbent_objective == pytest.approx(1.75, abs=OPT_TOL)


def test_a_mistyped_option_is_refused() -> None:
    with pytest.raises(TypeError, match="threads"):
        _solver().solve(_integer_model(), threads="one")


def test_version_is_a_tuple() -> None:
    v = _solver().version()
    assert isinstance(v, tuple)
    assert all(isinstance(p, int) for p in v)
