"""Solutions — what ``einheit.solve`` returns for a :class:`~einheit.form.problem.Problem`, and
one structure solved on its own.

The loops are einheit's (``einheit::form``, the architecture page ``algorithms``):

* ``einheit.solve(problem)`` solves a problem bound for ``einheit.mip`` (a formulation needing
  lazy cuts or pricing is eligible, because einheit runs the loops): it solves the linear
  relaxation and asks every separator of a picked instance for violated inequalities until none
  is found, then solves to integrality and asks the lazy separators about the integer point. A
  pick that generates its columns runs the column loop instead, pricing on einheit-lp's duals.
* :func:`solve_structure` solves one structure on its own, and is where **oracles** run: the
  first ``Algorithm`` whose predicates hold and whose name the core's registry resolves is asked
  first, and its answer is accepted only if the structure's default formulation confirms it.

Algorithms are named by string and run in the core; nothing callable is passed into a solve.
This module reads the caller's Python data, builds the one-structure model
:func:`solve_structure` solves, and wraps the core's answer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from einheit.form.bind import Pick, core_model, read
from einheit.form.data import Elem
from einheit.form.node import NodeId
from einheit.form.registry import ensure_installed
from einheit.form.symbolic import SetExpr, VarRef

if TYPE_CHECKING:
    from einheit.form import _core
    from einheit.form.model import Model
    from einheit.form.structure import Structure

__all__ = ["Release", "Solution", "solve_structure"]

Status = Literal[
    "optimal",
    "feasible",
    "bound",
    "infeasible",
    "unbounded",
    "time_limit",
    "node_limit",
    "gap_limit",
    "memory_limit",
    "iteration_limit",
    "stopped",
    "unknown",
    "unsupported",
]


@dataclass(frozen=True, slots=True)
class Release:
    """What ran for a reference: the algorithm's id, its exact version and a hash of its content.

    The solve log records one per algorithm used — the model file names only the reference, so
    this is what makes a run reproducible."""

    id: str
    version: str
    content_hash: str
    builtin: bool = True
    """Whether einheit's own code ran — the only kind whose answers are trusted as proofs."""

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "version": self.version,
            "content_hash": self.content_hash,
            "builtin": self.builtin,
        }


@dataclass(frozen=True)
class Solution:
    """A solved model, and what solved it — said plainly."""

    status: Status
    """``feasible``: a validated point from an algorithm that does not prove optimality.
    ``bound``: the optimum of a model with a declared relaxation picked — a bound on the true
    optimum, whose point need not be feasible for the structure. A limit (``time_limit``, …), a
    failed algorithm (``unknown``) or a required solver einheit does not have (``unsupported``)
    leaves no point, and the notes say why."""
    objective: float | None
    values: Mapping[str, float]
    """Column name → value."""
    picks: tuple[Pick, ...]
    realization: Mapping[str, str]
    """Instance → what realized it: a formulation name, or an algorithm id."""
    cuts: int
    """Inequalities the cut loops added."""
    notes: tuple[str, ...]
    """Every degradation and every choice worth knowing, one sentence each."""
    ran: tuple[Release, ...] = ()
    """The solve log: every algorithm that ran, by id, exact version and content hash."""
    objectives: tuple[float, ...] = ()
    """For a model with objectives at more than one priority, each level's optimum, highest
    priority first (``objective`` is the first); empty otherwise."""

    def _repr_html_(self) -> str:
        from einheit.form.display import solution_html

        return solution_html(self)


def solution_of(order: tuple[NodeId, ...], raw: _core.SolutionDict) -> Solution:
    """The core's solution as a :class:`Solution`, each pick's node read through ``order``."""
    return Solution(
        status=cast("Status", raw["status"]),
        objective=raw["objective"],
        values=dict(raw["values"]),
        picks=tuple(
            Pick(instance, formulation, reason, order[node], relaxes)
            for instance, formulation, reason, node, relaxes in raw["picks"]
        ),
        realization=dict(raw["realization"]),
        cuts=raw["cuts"],
        notes=tuple(raw["notes"]),
        ran=tuple(Release(*release) for release in raw["ran"]),
        objectives=tuple(raw["objectives"]),
    )


def structure_model(structure: type[Structure]) -> Model:
    """The model :func:`solve_structure` solves: ``structure`` attached as ``s``, each cost port
    pushed by its sense — all ``max`` ports maximized as they stand, so a value reads as a value;
    any ``min`` port turns the sum into a minimization."""
    from einheit.form.model import Model
    from einheit.form.structure import StructureCall

    model = Model(structure.__name__)
    handle = model.add(StructureCall(structure, {}), name="s")
    template = structure.__template__
    senses = {
        name: str(template.graph.node(port).get("sense") or "min")
        for name, port in template.ports.items()
        if template.graph.node(port).get("port_kind") == "cost"
    }
    if senses:
        maximize = all(sense == "max" for sense in senses.values())
        objective = None
        for name, sense in senses.items():
            handle_term = getattr(handle, name)
            if isinstance(handle_term, VarRef):  # an indexed cost port: all its elements
                elements = SetExpr(model.graph, model.graph.node(handle_term.node_id).children[0])
                term = model.sum(elements, lambda k, ref=handle_term: ref[k])
            else:
                term = handle_term
            if not maximize and sense == "max":
                term = -term
            objective = term if objective is None else objective + term
        assert objective is not None
        if maximize:
            model.maximize(objective)
        else:
            model.minimize(objective)
    return model


def solve_structure(
    structure: type[Structure],
    data: Mapping[str, object],
    *,
    ports: Mapping[str, Mapping[Elem, tuple[float, float]]] | None = None,
    select: str | None = None,
    algorithms: bool = True,
    cuts: bool = True,
    time_limit: float | None = None,
) -> Solution:
    """Solve one structure on its own: its cost ports pushed by their sense, ``ports`` bounding
    its ports, ``data`` keyed by input name.

    Algorithms are tried first (unless ``algorithms=False`` or a formulation is ``select``-ed):
    the first whose predicates hold and whose name resolves; its answer is accepted only if the
    default formulation confirms it. Otherwise the formulations solve it.
    """
    ensure_installed()
    model = structure_model(structure)
    core = core_model(model.graph, model.roots)
    names, sets, params, violations = read(core, {f"s.{k}": v for k, v in data.items()})
    raw = core.model.solve_structure(
        names=names,
        sets=sets,
        params=params,
        violations=violations,
        default=structure.__template__.default,
        ports=None
        if ports is None
        else {port: list(bounds.items()) for port, bounds in ports.items()},
        select=select,
        algorithms=algorithms,
        cuts=cuts,
        time_limit=time_limit,
    )
    return solution_of(core.order, raw)
