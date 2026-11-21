"""Smoke tests for the `einheit` Python bindings.

Checks the wrapper marshals types across the FFI boundary correctly and that a solve
reaches the known optimum — the Rust suite owns deep solver correctness; this guards the
*binding*. Two layers:

* a self-contained inline MPS (hand-checked optimum), so the test needs no fixtures, and
* the Netlib `afiro` fixture (published optimum -464.7531428571), a drift guard shared
  with the Rust tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import einheit

# max 3x + 2y  s.t.  x + y <= 4,  x + 3y <= 6,  x,y >= 0.
# Vertices (0,0)=0, (4,0)=12, (0,2)=4, (3,1)=11 -> optimum 12 at (4,0).
MAXIMIZE_MPS = """\
NAME          MAXIMIZE
OBJSENSE
    MAXIMIZE
ROWS
 N  profit
 L  c1
 L  c2
COLUMNS
    x         profit         3.0   c1             1.0
    x         c2             1.0
    y         profit         2.0   c1             1.0
    y         c2             3.0
RHS
    rhs       c1             4.0   c2             6.0
BOUNDS
ENDATA
"""

# afiro.mps lives in the einheit-lp crate's fixtures, shared with the Rust suite.
AFIRO = Path(__file__).resolve().parents[2] / "einheit" / "tests" / "fixtures" / "afiro.mps"
AFIRO_OPTIMUM = -464.7531428571


def test_version_is_exposed() -> None:
    assert isinstance(einheit.__version__, str)
    assert einheit.__version__


def test_the_build_is_exposed_beside_the_version() -> None:
    """The version is written once per release, so a module and a binary from two commits of one
    cycle report the same version; the build stamp is what tells them apart."""
    assert isinstance(einheit.__build__, str) and einheit.__build__
    assert isinstance(einheit.__build_commit__, str) and einheit.__build_commit__
    if einheit.__build_commit__ != "unknown":
        assert len(einheit.__build_commit__) == 40
        core = einheit.__build__.removesuffix("-dirty")
        short = core.rsplit("-g", 1)[-1]
        assert einheit.__build_commit__.startswith(short)


def test_parse_exposes_shape() -> None:
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    assert lp.name == "MAXIMIZE"
    assert lp.num_rows == 2
    assert lp.num_cols == 2
    assert lp.nnz == 4
    assert "Model(" in repr(lp)


def test_col_and_row_names_are_index_aligned() -> None:
    # The names are the bridge external modeling layers use to map solve.x[j] back
    # to their own variables, so they must match the MPS labels and the shape.
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    assert lp.col_names == ["x", "y"]
    assert len(lp.col_names) == lp.num_cols
    assert lp.row_names == ["c1", "c2"]
    assert len(lp.row_names) == lp.num_rows
    # x is index-aligned with col_names — the contract the backends rely on.
    sol = einheit.solve(lp)
    assert len(sol.x) == len(lp.col_names)


def test_solve_reaches_inline_optimum() -> None:
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    sol = einheit.solve(lp)
    assert sol.is_optimal
    assert sol.status == "optimal"
    assert sol.objective == pytest.approx(12.0, abs=1e-6)
    assert len(sol.x) == lp.num_cols
    # The optimal vertex is (4, 0); we assert the value, not a specific vertex order,
    # but feasibility of the returned point is cheap to confirm here.
    x, y = sol.x
    assert x + y <= 4.0 + 1e-6
    assert x + 3.0 * y <= 6.0 + 1e-6
    assert sol.iterations >= 0


def test_solve_afiro_known_optimum() -> None:
    if not AFIRO.exists():
        pytest.skip(f"afiro fixture not found at {AFIRO}")
    lp = einheit.parse_mps(AFIRO.read_text())
    sol = einheit.solve(lp)
    assert sol.is_optimal
    assert sol.objective == pytest.approx(AFIRO_OPTIMUM, abs=1e-6)
    assert len(sol.x) == lp.num_cols


def test_max_iters_can_force_iteration_limit() -> None:
    # A 0-iteration cap cannot reach the optimum of a problem that needs pivots, so the
    # status must be the honest "iteration_limit" (a proof of nothing), not "optimal".
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    sol = einheit.solve(lp, max_iters=0)
    assert sol.status == "iteration_limit"
    assert not sol.is_optimal


def test_parse_error_raises_value_error() -> None:
    with pytest.raises(ValueError):
        einheit.parse_mps("this is not an MPS file")


# ── parse_lp tests ────────────────────────────────────────────────────────────

# Same model as MAXIMIZE_MPS, written in LP format.
# max 3x + 2y  s.t.  x + y <= 4,  x + 3y <= 6,  x,y >= 0.  Optimum: 12 at (4,0).
MAXIMIZE_LP = """\
\\Problem name: MAXIMIZE
Maximize
 profit: 3 x + 2 y
Subject To
 c1: x + y <= 4
 c2: x + 3 y <= 6
Bounds
 0 <= x
 0 <= y
End
"""


def test_parse_lp_exposes_shape() -> None:
    lp = einheit.parse_lp(MAXIMIZE_LP)
    assert lp.num_rows == 2
    assert lp.num_cols == 2
    assert lp.nnz == 4
    assert "Model(" in repr(lp)


def test_parse_lp_col_and_row_names() -> None:
    lp = einheit.parse_lp(MAXIMIZE_LP)
    assert lp.col_names == ["x", "y"]
    assert lp.row_names == ["c1", "c2"]
    assert len(lp.col_names) == lp.num_cols
    assert len(lp.row_names) == lp.num_rows


def test_parse_lp_solve_reaches_known_optimum() -> None:
    # The LP-format reader and MPS reader should produce byte-equivalent models; both
    # should reach the same optimum. This guards the binding, not the solver.
    lp = einheit.parse_lp(MAXIMIZE_LP)
    sol = einheit.solve(lp)
    assert sol.is_optimal
    assert sol.status == "optimal"
    assert sol.objective == pytest.approx(12.0, abs=1e-6)
    assert len(sol.x) == lp.num_cols
    x, y = sol.x
    assert x + y <= 4.0 + 1e-6
    assert x + 3.0 * y <= 6.0 + 1e-6


def test_parse_lp_error_raises_value_error() -> None:
    with pytest.raises(ValueError):
        einheit.parse_lp("this is not an LP file")


# ── ModelBuilder tests ───────────────────────────────────────────────────────────


def _maximize_lp_via_builder() -> einheit.Model:
    """Build the same max 3x+2y model as MAXIMIZE_MPS via ModelBuilder."""
    import math

    b = einheit.ModelBuilder("MAXIMIZE")
    b.sense("maximize")
    x = b.add_var("x", 3.0, 0.0, math.inf)
    y = b.add_var("y", 2.0, 0.0, math.inf)
    b.add_constraint("c1", [(x, 1.0), (y, 1.0)], -math.inf, 4.0)
    b.add_constraint("c2", [(x, 1.0), (y, 3.0)], -math.inf, 6.0)
    return b.build()


def test_builder_exposes_shape() -> None:
    lp = _maximize_lp_via_builder()
    assert lp.name == "MAXIMIZE"
    assert lp.num_rows == 2
    assert lp.num_cols == 2
    assert lp.nnz == 4
    assert "Model(" in repr(lp)


def test_builder_col_and_row_names() -> None:
    lp = _maximize_lp_via_builder()
    assert lp.col_names == ["x", "y"]
    assert lp.row_names == ["c1", "c2"]
    assert len(lp.col_names) == lp.num_cols
    assert len(lp.row_names) == lp.num_rows


def test_builder_solve_reaches_known_optimum() -> None:
    # The builder should produce the same Model as parse_mps/parse_lp, reaching the
    # same known optimum (12 at vertex (4,0)).  Guards the binding, not the solver.
    lp = _maximize_lp_via_builder()
    sol = einheit.solve(lp)
    assert sol.is_optimal
    assert sol.status == "optimal"
    assert sol.objective == pytest.approx(12.0, abs=1e-6)
    assert len(sol.x) == lp.num_cols
    x_val, y_val = sol.x
    assert x_val + y_val <= 4.0 + 1e-6
    assert x_val + 3.0 * y_val <= 6.0 + 1e-6


def test_builder_varref_index() -> None:
    import math

    b = einheit.ModelBuilder()
    x = b.add_var("x", 0.0, 0.0, math.inf)
    y = b.add_var("y", 0.0, 0.0, math.inf)
    assert x.index == 0
    assert y.index == 1
    assert "VarRef(" in repr(x)


def test_builder_error_on_empty_variable_bounds() -> None:
    # lower > upper on a variable must raise ValueError at build().
    b = einheit.ModelBuilder()
    b.add_var("x", 1.0, 5.0, 2.0)  # inverted bounds
    with pytest.raises(ValueError, match="empty interval"):
        b.build()


def test_builder_error_on_empty_constraint_bounds() -> None:
    import math

    b = einheit.ModelBuilder()
    x = b.add_var("x", 1.0, 0.0, math.inf)
    b.add_constraint("bad", [(x, 1.0)], 10.0, 1.0)  # 10 <= x <= 1
    with pytest.raises(ValueError, match="empty interval"):
        b.build()


def test_builder_error_on_foreign_varref() -> None:
    # A VarRef from a different builder must raise ValueError at build().
    import math

    other = einheit.ModelBuilder()
    foreign = other.add_var("z", 0.0, 0.0, math.inf)

    b = einheit.ModelBuilder()  # empty — no variables
    b.add_constraint("c", [(foreign, 1.0)], -math.inf, 1.0)
    with pytest.raises(ValueError):
        b.build()


def test_builder_invalid_sense_raises_value_error() -> None:
    b = einheit.ModelBuilder()
    with pytest.raises(ValueError):
        b.sense("bogus")


def test_builder_default_sense_is_minimize() -> None:
    import math

    b = einheit.ModelBuilder()
    x = b.add_var("x", 1.0, 0.0, 10.0)  # minimize x, x in [0,10] -> optimal at 0
    b.add_constraint("c", [(x, 1.0)], 0.0, math.inf)
    lp = b.build()
    sol = einheit.solve(lp)
    assert sol.is_optimal
    assert sol.objective == pytest.approx(0.0, abs=1e-6)


def test_builder_objective_offset() -> None:
    import math

    b = einheit.ModelBuilder()
    b.objective_offset(7.0)
    x = b.add_var("x", 1.0, 3.0, 3.0)  # fixed at 3, obj = 1*3 + 7 = 10
    b.add_constraint("c", [(x, 1.0)], -math.inf, 10.0)
    lp = b.build()
    sol = einheit.solve(lp)
    assert sol.is_optimal
    assert sol.objective == pytest.approx(10.0, abs=1e-6)


# ── solve() Options kwargs tests ──────────────────────────────────────────────

# Same max-3x+2y model used throughout — known optimum 12 at (4,0).


def test_solve_dual_driver_reaches_optimum() -> None:
    # The dual driver must reach the same known optimum as the primal driver.
    # This guards the binding, not the solver.
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    sol = einheit.solve(lp, driver="dual")
    assert sol.is_optimal
    assert sol.objective == pytest.approx(12.0, abs=1e-6)


def test_solve_presolve_true_reaches_optimum() -> None:
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    sol = einheit.solve(lp, presolve=True)
    assert sol.is_optimal
    assert sol.objective == pytest.approx(12.0, abs=1e-6)


def test_solve_presolve_false_reaches_optimum() -> None:
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    sol = einheit.solve(lp, presolve=False)
    assert sol.is_optimal
    assert sol.objective == pytest.approx(12.0, abs=1e-6)


def test_solve_edge_weight_dantzig_reaches_optimum() -> None:
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    sol = einheit.solve(lp, driver="dual", edge_weight="dantzig")
    assert sol.is_optimal
    assert sol.objective == pytest.approx(12.0, abs=1e-6)


def test_solve_edge_weight_steepest_reaches_optimum() -> None:
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    sol = einheit.solve(lp, driver="dual", edge_weight="steepest")
    assert sol.is_optimal
    assert sol.objective == pytest.approx(12.0, abs=1e-6)


def test_solve_none_kwargs_match_default() -> None:
    # None for every kwarg must produce identical results to bare solve().
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    sol_default = einheit.solve(lp)
    sol_none = einheit.solve(lp, max_iters=None, driver=None, presolve=None, edge_weight=None)
    assert sol_default.status == sol_none.status
    assert sol_default.objective == pytest.approx(sol_none.objective, abs=1e-12)


def test_solve_invalid_driver_raises_value_error() -> None:
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    with pytest.raises(ValueError):
        einheit.solve(lp, driver="bogus")


def test_solve_invalid_edge_weight_raises_value_error() -> None:
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    with pytest.raises(ValueError):
        einheit.solve(lp, edge_weight="bogus")


# ── farkas_ray tests ──────────────────────────────────────────────────────────

# Contradictory LP: x >= 2 AND x <= 1.  No feasible point.
CONTRADICTORY_LP = """\
\\Problem name: contradictory
Minimize
 obj: x
Subject To
 lb: x >= 2
 ub: x <= 1
Bounds
 0 <= x
End
"""


def test_farkas_ray_is_none_on_optimal() -> None:
    # A feasible, bounded solve must produce None for farkas_ray regardless of driver.
    lp = einheit.parse_lp(MAXIMIZE_LP)
    sol = einheit.solve(lp)
    assert sol.is_optimal
    assert sol.farkas_ray is None


def test_farkas_ray_is_none_on_primal_driver() -> None:
    # The primal driver never produces a Farkas ray — None even on infeasible.
    lp = einheit.parse_lp(CONTRADICTORY_LP)
    sol = einheit.solve(lp, driver="primal")
    assert sol.status == "infeasible"
    assert sol.farkas_ray is None


def test_farkas_ray_length_equals_num_rows() -> None:
    # The dual driver must produce a Farkas ray on an infeasible model (contract: Infeasible + dual
    # driver => Some(ray)), and the ray y has length m (one entry per constraint row).
    #
    # `presolve=False` is load-bearing, not tidiness: presolve proves this model infeasible in ZERO
    # iterations, the dual driver never runs, and the contract -- documented on `farkas_ray`
    # as "non-None only when the DUAL DRIVER concludes infeasible" -- is then satisfied by a `None`.
    # Without the pin this asserts on a code path it never reached.
    lp = einheit.parse_lp(CONTRADICTORY_LP)
    sol = einheit.solve(lp, driver="dual", presolve=False)
    assert sol.status == "infeasible"
    assert sol.farkas_ray is not None
    assert len(sol.farkas_ray) == lp.num_rows


def test_a_coefficient_above_1e15_is_refused_before_the_solve() -> None:
    """A constraint matrix entry above 1e15 raises ValueError, as the CLI refuses the model."""
    huge = MAXIMIZE_MPS.replace("y         c2             3.0", "y         c2             2e16")
    with pytest.raises(ValueError, match="above the limit"):
        einheit.solve(einheit.parse_mps(huge))
    # An entry at the limit still solves.
    at_limit = MAXIMIZE_MPS.replace("y         c2             3.0", "y         c2             1e15")
    assert einheit.solve(einheit.parse_mps(at_limit)).status == "optimal"
