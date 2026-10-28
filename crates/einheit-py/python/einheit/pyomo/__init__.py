"""Pyomo solver backend for Einheit.

Registers ``einheit`` as a Pyomo solver (the modern ``pyomo.contrib.solver``
interface) so a Pyomo model can be solved by the native einheit solver — the simplex method
for a linear program, branch and bound (a preview) for a model with integer or binary
variables:

.. code:: python

    import pyomo.environ as pyo
    import einheit.pyomo  # registers the backend

    m = pyo.ConcreteModel()
    m.x = pyo.Var(domain=pyo.NonNegativeReals)
    m.obj = pyo.Objective(expr=m.x, sense=pyo.minimize)
    m.c = pyo.Constraint(expr=m.x >= 3)

    res = pyo.SolverFactory("einheit").solve(m)
    print(pyo.value(m.x))  # 3.0

How it works (thin, MPS-bridged): the model is written to a temporary MPS file with
``symbolic_solver_labels=True``; einheit parses and solves it; the primal solution
``x[j]`` is mapped back to the Pyomo ``Var`` via ``Lp.col_names[j]`` and the writer's
symbol map (the MPS column label, e.g. ``x(1)`` for ``x[1]``, is the bridge — not the
raw Pyomo name). See ``crates/einheit-py`` and the einheit wiki.

**Integer variables:** a model with integer or binary variables is solved by branch and
bound, which is a preview: the first such solve in a process issues
:class:`einheit.PreviewWarning`. ``solve(m, relax=True)`` solves the continuous relaxation
instead, and ``time_limit``, ``rel_gap``, ``node_limit`` and ``threads`` set the search's time
limit, relative gap, node limit and racers. A limit stop with an incumbent loads it, with a
``feasible`` solution status, and the search's bound is ``objective_bound``.

**Scope / gaps:** no SOS variables, no quadratic terms, and duals are not yet surfaced by the
bindings.
"""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING, TypeVar

import einheit

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyomo.core.base.block import BlockData
    from pyomo.core.base.var import VarData

__all__ = ["EinheitSolver"]


def _require_pyomo() -> None:
    """Import-time guard with a friendly message if Pyomo is missing.

    Pyomo is an *optional* dependency of the ``einheit`` package (install with
    ``pip install einheit[pyomo]``); importing this module without it should explain
    the fix, not raise a bare ``ModuleNotFoundError`` from deep in the imports.
    """
    try:
        import pyomo  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised via message only
        raise ModuleNotFoundError(
            "einheit.pyomo requires Pyomo. Install it with `pip install einheit[pyomo]` "
            "or `pip install pyomo`."
        ) from exc


_require_pyomo()

from pyomo.common.collections import ComponentMap  # noqa: E402
from pyomo.common.config import ConfigDict  # noqa: E402
from pyomo.contrib.solver.common.base import Availability, SolverBase  # noqa: E402
from pyomo.contrib.solver.common.factory import SolverFactory  # noqa: E402
from pyomo.contrib.solver.common.results import (  # noqa: E402
    Results,
    SolutionStatus,
    TerminationCondition,
)
from pyomo.contrib.solver.common.solution_loader import SolutionLoader  # noqa: E402
from pyomo.opt import WriterFactory  # noqa: E402

# einheit's wire status -> Pyomo (termination_condition, solution_status), for an LP outcome or
# a MIP proof. A MIP limit stop is mapped by `_LIMITS`, its solution status by whether it holds
# an incumbent.
_STATUS_MAP: dict[str, tuple[TerminationCondition, SolutionStatus]] = {
    "optimal": (
        TerminationCondition.convergenceCriteriaSatisfied,
        SolutionStatus.optimal,
    ),
    "infeasible": (TerminationCondition.provenInfeasible, SolutionStatus.infeasible),
    "unbounded": (TerminationCondition.unbounded, SolutionStatus.noSolution),
    "iteration_limit": (TerminationCondition.iterationLimit, SolutionStatus.noSolution),
}

_LIMITS: dict[str, TerminationCondition] = {
    "time_limit": TerminationCondition.maxTimeLimit,
    "node_limit": TerminationCondition.iterationLimit,
    "gap_limit": TerminationCondition.convergenceCriteriaSatisfied,
    "memory_limit": TerminationCondition.unknown,
    "stopped": TerminationCondition.interrupted,
    "unknown": TerminationCondition.unknown,
}

_T = TypeVar("_T", bool, int, float)


def _option(kwargs: dict[str, object], name: str, kind: type[_T]) -> _T | None:
    """The solve option ``name``, checked to be a ``kind``; ``None`` when not given."""
    value = kwargs.get(name)
    if value is None:
        return None
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise TypeError(f"the einheit option {name!r} must be {kind.__name__}, got {value!r}")
    return value


class _EinheitSolutionLoader(SolutionLoader):
    """Loads einheit's primal solution back into the Pyomo model.

    Holds the already-resolved ``{VarData: value}`` map (built in :meth:`solve` from
    ``Lp.col_names`` and the writer's symbol map). ``SolutionLoader.load_vars`` calls
    :meth:`get_vars`, so implementing that is the whole contract.
    """

    def __init__(self, primals: ComponentMap) -> None:
        # ComponentMap keys by object id — VarData is unhashable, so a plain dict
        # cannot hold Pyomo components as keys.
        self._primals = primals

    def get_vars(self, vars_to_load: Sequence[VarData] | None = None) -> ComponentMap:
        if vars_to_load is None:
            return self._primals
        wanted = ComponentMap((v, None) for v in vars_to_load)
        return ComponentMap((v, val) for v, val in self._primals.items() if v in wanted)


class EinheitSolver(SolverBase):
    """Pyomo solver backend that solves a model with einheit.

    Registered as ``einheit`` on Pyomo's (modern) ``SolverFactory``. A model with
    integer/binary variables is solved by branch and bound; ``relax=True`` solves its
    continuous relaxation.
    """

    CONFIG = ConfigDict()

    def available(self) -> Availability:
        # The native solver ships in the same wheel, so it is always importable.
        return Availability.FullLicense

    def version(self) -> tuple[int, ...]:
        # einheit.__version__ is "0.0.0"-style; surface it as a numeric tuple.
        parts: list[int] = []
        for piece in einheit.__version__.split("."):
            try:
                parts.append(int(piece))
            except ValueError:
                break
        return tuple(parts)

    def solve(self, model: BlockData, **kwargs: object) -> Results:
        # 1. The options einheit reads: `relax`, and for a MIP the search's limits.
        relax = bool(_option(kwargs, "relax", bool))

        # 2. Write the model to MPS with symbolic labels and capture the symbol map —
        #    the bridge from MPS column label back to the Pyomo Var.
        writer = WriterFactory.get_class("mps")()
        tmpdir = tempfile.mkdtemp(prefix="einheit-pyomo-")
        mps_path = os.path.join(tmpdir, "model.mps")
        _fname, symbol_map = writer(
            model,
            mps_path,
            lambda *_a, **_k: True,  # solver_capability: accept everything we wrote
            {"symbolic_solver_labels": True},
        )

        with open(mps_path) as fh:
            lp = einheit.parse_mps(fh.read())
        if lp.has_integer_vars and not relax:
            sol = einheit.solve(
                lp,
                time_limit=_option(kwargs, "time_limit", float),
                mip_gap=_option(kwargs, "rel_gap", float),
                node_limit=_option(kwargs, "node_limit", int),
                racers=_option(kwargs, "threads", int),
            )
        else:
            sol = einheit.solve(lp, relax=lp.has_integer_vars)

        # 3. Build the results object and (if there is a point) the primal map by column NAME.
        results = Results()
        results.solver_name = "einheit"
        results.solver_version = self.version()
        has_point = sol.is_optimal or (sol.nodes is not None and bool(sol.x))
        if sol.status in _LIMITS:
            term = _LIMITS[sol.status]
            status = SolutionStatus.feasible if has_point else SolutionStatus.noSolution
        else:
            term, status = _STATUS_MAP.get(
                sol.status, (TerminationCondition.unknown, SolutionStatus.noSolution)
            )
        results.termination_condition = term
        results.solution_status = status
        if sol.dual_bound is not None:
            results.objective_bound = sol.dual_bound

        if has_point:
            results.incumbent_objective = sol.objective
            primals = self._map_primals(lp, sol, symbol_map)
            # Results.solution_loader is a config-declared slot typed as ConfigValue in
            # Pyomo's stubs; assigning a loader is the documented contract at runtime.
            results.solution_loader = _EinheitSolutionLoader(primals)  # type: ignore[assignment]

        return results

    @staticmethod
    def _map_primals(lp: einheit.Lp, sol: einheit.Solution, symbol_map: object) -> ComponentMap:
        """Map ``sol.x[j]`` to the Pyomo ``VarData`` via the MPS column label.

        ``lp.col_names[j]`` is the MPS label written for column ``j`` (e.g. ``x(1)``);
        ``symbol_map.bySymbol[label]`` is the Pyomo component it came from. Labels not
        in the symbol map (e.g. an objective row's symbol) are skipped — only real
        variables get loaded. Keyed by a ``ComponentMap`` since ``VarData`` is unhashable.
        """
        from pyomo.core.base.var import VarData

        by_symbol = symbol_map.bySymbol  # type: ignore[attr-defined]
        primals: ComponentMap = ComponentMap()
        for label, value in zip(lp.col_names, sol.x, strict=True):
            comp = by_symbol.get(label)
            if isinstance(comp, VarData):
                primals[comp] = value
        return primals


# Register on Pyomo's modern SolverFactory under the name "einheit".
SolverFactory.register(
    name="einheit",
    doc="Einheit — an LP and MILP (preview) solver (native, via PyO3 bindings).",
)(EinheitSolver)
