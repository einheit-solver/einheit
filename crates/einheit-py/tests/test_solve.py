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

# afiro.mps lives in the lp-einheit crate's fixtures, shared with the Rust suite.
AFIRO = Path(__file__).resolve().parents[2] / "lp-einheit" / "tests" / "fixtures" / "afiro.mps"
AFIRO_OPTIMUM = -464.7531428571


def test_version_is_exposed() -> None:
    assert isinstance(einheit.__version__, str)
    assert einheit.__version__


def test_parse_exposes_shape() -> None:
    lp = einheit.parse_mps(MAXIMIZE_MPS)
    assert lp.name == "MAXIMIZE"
    assert lp.num_rows == 2
    assert lp.num_cols == 2
    assert lp.nnz == 4
    assert "Lp(" in repr(lp)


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
    assert "Lp(" in repr(lp)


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
