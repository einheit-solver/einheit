"""PuLP solver backend for Einheit.

Exposes :class:`EinheitSolver`, a :class:`pulp.LpSolver` subclass, so a PuLP model can
be solved by the native einheit LP solver:

.. code:: python

    import pulp
    from einheit.pulp import EinheitSolver

    prob = pulp.LpProblem("demo", pulp.LpMaximize)
    x = pulp.LpVariable("x", lowBound=0)
    y = pulp.LpVariable("y", lowBound=0)
    prob += 3 * x + 2 * y
    prob += x + y <= 4
    prob += x + 3 * y <= 6

    prob.solve(EinheitSolver(msg=False))
    print(pulp.value(x), pulp.value(y))  # 4.0 0.0

How it works (thin, MPS-bridged): the model is written to a temporary MPS file, einheit
parses and solves it, and the primal solution ``x[j]`` is mapped back onto each PuLP
``LpVariable`` by name via ``Lp.col_names`` (which mirror the MPS column labels PuLP
wrote). Mirrors the sibling :mod:`einheit.pyomo` backend.

**Objective sense:** the model is written with ``with_objsense=True`` so PuLP emits a
real MPS ``OBJSENSE`` section. PuLP's default writes the sense as a ``*SENSE:`` comment,
which einheit's parser ignores — it would silently minimize a maximize model. The
explicit ``OBJSENSE`` is what makes maximize models correct.

**Scope / gaps (issue #22):** einheit solves **linear programs** today — no integer or
binary variables, no SOS/quadratic terms, and duals/reduced costs are not yet surfaced
by the bindings. A model with integrality is **rejected** with a clear error rather than
silently relaxed, matching the einheit.pyomo backend. Relax integrality (or drop the
integer category) to solve the continuous relaxation with einheit.
"""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING

import einheit

if TYPE_CHECKING:
    from pulp import LpProblem

__all__ = ["EinheitSolver"]


def _require_pulp() -> None:
    """Import-time guard with a friendly message if PuLP is missing.

    PuLP is an *optional* dependency of the ``einheit`` package (install with
    ``pip install einheit[pulp]``); importing this module without it should explain the
    fix, not raise a bare ``ModuleNotFoundError`` from deep in the imports.
    """
    try:
        import pulp  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised via message only
        raise ModuleNotFoundError(
            "einheit.pulp requires PuLP. Install it with `pip install einheit[pulp]` "
            "or `pip install pulp`."
        ) from exc


_require_pulp()

from pulp import (  # noqa: E402
    LpSolver,
    LpStatusInfeasible,
    LpStatusNotSolved,
    LpStatusOptimal,
    LpStatusUnbounded,
)
from pulp.constants import (  # noqa: E402
    LpSolutionInfeasible,
    LpSolutionNoSolutionFound,
    LpSolutionOptimal,
)

# einheit's wire status -> PuLP (objective status, solution status). einheit reports LP
# outcomes; the mapping is exact for the four it can return. PuLP draws no distinction
# between "no solution because unbounded" and "...because the cap was hit", so both map
# to the same not-solved / no-solution pair.
_STATUS_MAP: dict[str, tuple[int, int]] = {
    "optimal": (LpStatusOptimal, LpSolutionOptimal),
    "infeasible": (LpStatusInfeasible, LpSolutionInfeasible),
    "unbounded": (LpStatusUnbounded, LpSolutionNoSolutionFound),
    "iteration_limit": (LpStatusNotSolved, LpSolutionNoSolutionFound),
}


class EinheitSolver(LpSolver):
    """PuLP solver backend that solves a model with the einheit LP solver.

    Use like any other PuLP solver: ``prob.solve(EinheitSolver())``. LP only — a model
    with integer/binary variables is rejected (issue #22 documents the gap); relax
    integrality to solve the continuous relaxation.
    """

    name = "EinheitSolver"

    def available(self) -> bool:
        """Whether the backend can run — the native solver ships in the same wheel."""
        return True

    def actualSolve(self, lp: LpProblem) -> int:
        """Solve ``lp`` in place: set its status and variable values, return the status.

        Writes ``lp`` to a temporary MPS file (with an explicit ``OBJSENSE`` section),
        hands it to einheit, then assigns the primal solution back onto ``lp``'s
        variables by name. Mirrors what PuLP's bundled solvers do in ``actualSolve``.
        """
        self._reject_unsupported(lp)

        with tempfile.TemporaryDirectory(prefix="einheit-pulp-") as tmpdir:
            mps_path = os.path.join(tmpdir, "model.mps")
            # with_objsense=True -> a real MPS OBJSENSE section (not a *SENSE: comment),
            # so einheit honours maximize. mip=0 writes the continuous relaxation; we have
            # already rejected integrality above, so this only affects bound formatting.
            lp.writeMPS(mps_path, mip=0, with_objsense=True)
            with open(mps_path) as fh:
                model = einheit.parse_mps(fh.read())

        sol = einheit.solve(model)

        obj_status, sol_status = _STATUS_MAP.get(
            sol.status, (LpStatusNotSolved, LpSolutionNoSolutionFound)
        )
        lp.assignStatus(obj_status, sol_status)

        if sol.is_optimal:
            self._assign_primals(lp, model, sol)

        return obj_status

    @staticmethod
    def _reject_unsupported(lp: LpProblem) -> None:
        """Raise if the model has integer/binary variables — einheit is LP-only."""
        from pulp.constants import LpContinuous

        for var in lp.variables():
            if var.cat != LpContinuous:
                raise ValueError(
                    "einheit solves linear programs only (issue #22): variable "
                    f"{var.name!r} is {var.cat}. Relax integrality (cat='Continuous') "
                    "to solve the continuous relaxation with einheit."
                )

    @staticmethod
    def _assign_primals(lp: LpProblem, model: einheit.Lp, sol: einheit.Solution) -> None:
        """Map ``sol.x[j]`` onto ``lp``'s variables by name via ``model.col_names``.

        ``model.col_names[j]`` is the MPS column label einheit parsed — the same name
        PuLP wrote for the variable — so it keys straight into PuLP's variable dict.
        Columns with no matching variable (none, for a model PuLP itself wrote) are
        skipped. ``LpProblem.assignVarsVals`` writes ``varValue`` on each variable.
        """
        by_name = {var.name: var for var in lp.variables()}
        values = {
            name: value
            for name, value in zip(model.col_names, sol.x, strict=True)
            if name in by_name
        }
        lp.assignVarsVals(values)
