"""A model bound to its data for one solver — what ``einheit.solve`` solves.

einheit_form holds no solver. :func:`problem` binds a model for the solver its request names, and
``einheit.solve(problem)`` solves it, as it solves an ``Model``::

    import einheit
    import einheit.form as ef

    p = ef.problem(m, data, select={"tour": "dfj"}, settings={"rounds": 20})
    sol = einheit.solve(p, time_limit=60)
    print(sol.status, sol.objective, sol.realization)

The request goes in at bind time because the solver decides which formulations are eligible: one
stating an indicator only for a solver that enforces indicators, one needing lazy cuts or pricing
only where einheit runs that algorithm in a loop. The solvers are einheit's own:

* ``einheit.mip`` (the default) runs branch and bound with the cut loops, or the column loop when a
  pick generates its columns. Settings: ``cuts`` (strengthening cuts, default ``True``; lazy cuts
  always run, inside the search, since they complete a formulation), ``rounds`` (rounds of the
  root cut loop and of the column loop, default 50) and ``time_limit`` (seconds per einheit solve).
* ``einheit.lp`` solves the flat model's linear relaxation, with no indicator formulation
  eligible. Setting: ``time_limit``.

A request for another solver is stood in for by ``einheit.mip`` and the solution's notes say so;
with ``required=True`` nothing is solved and the status is ``unsupported``. A setting the solver
does not read is refused when the problem is bound.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from einheit.form.bind import BindMode, Pick, Selection, core_model, read
from einheit.form.registry import ensure_installed
from einheit.form.solve import Solution, solution_of

if TYPE_CHECKING:
    from einheit.form import _core
    from einheit.form.model import Model
    from einheit.form.node import NodeId

__all__ = ["DEFAULT_SOLVER", "Problem", "problem"]

DEFAULT_SOLVER = "einheit.mip"
"""The solver a problem asks for unless it names another: einheit's branch and bound."""

Setting = bool | int | float | str


class Problem:
    """A model bound to its data for one solver. Made by :func:`problem`; solved by
    ``einheit.solve``."""

    __slots__ = ("_core", "_order", "settings")

    def __init__(
        self,
        core: _core.Problem,
        order: tuple[NodeId, ...],
        settings: Mapping[str, Setting],
    ) -> None:
        self._core = core
        self._order = order
        self.settings: Mapping[str, Setting] = dict(settings)
        """The solver's settings, by name."""

    @property
    def solver(self) -> str:
        """The id of the solver it asks for."""
        return self._core.solver[0]

    @property
    def version(self) -> str | None:
        """The version requirement on that solver, if any."""
        return self._core.solver[1]

    @property
    def required(self) -> bool:
        """Whether only that solver may run it."""
        return self._core.solver[2]

    @property
    def picks(self) -> tuple[Pick, ...]:
        """For every attached instance: the formulation bind chose for this solver, and why."""
        return tuple(
            Pick(instance, formulation, reason, self._order[node], relaxes)
            for instance, formulation, reason, node, relaxes in self._core.bound()["picks"]
        )

    def _einheit_solve(self, *, time_limit: float | None, relax: bool) -> Solution:
        """What ``einheit.solve`` runs: a limit, a failed algorithm and a required solver einheit
        does not have are statuses, with the reason in the notes."""
        return solution_of(self._order, self._core.solve(time_limit=time_limit, relax=relax))

    def __repr__(self) -> str:
        need = ", required" if self.required else ""
        return f"Problem(solver={self.solver!r}{need}, picks={len(self.picks)})"


def problem(
    model: Model,
    data: Mapping[str, object],
    *,
    select: Selection | None = None,
    mode: BindMode = "demand",
    solver: str = DEFAULT_SOLVER,
    settings: Mapping[str, Setting] | None = None,
    required: bool = False,
    version: str | None = None,
) -> Problem:
    """Bind ``model`` to ``data`` for the solver ``solver`` names, with its ``settings``.

    ``select`` maps an attached instance to the formulation it is flattened with; ``mode`` is
    bind's coverage mode. Raises :class:`~einheit.form.errors.DataGapError` when the data does not
    bind, and :class:`~einheit.form.errors.TypeMismatchError` for a selection or a setting the
    solver cannot take."""
    ensure_installed()
    core = core_model(model.graph, model.roots)
    names, sets, params, violations = read(core, data)
    chosen = dict(settings or {})
    bound = core.model.problem(
        names=names,
        sets=sets,
        params=params,
        violations=violations,
        mode=mode,
        select=dict(select or {}),
        solver=solver,
        version=version,
        required=required,
        settings=list(chosen.items()),
    )
    return Problem(bound, core.order, chosen)
