"""Bind — a model's data handed to the Rust core, and what the core made of it.

The semantics live in the core (``einheit.form._core``, the architecture page ``bind``): demand
analysis, selection, the evaluator walk, the :class:`DataGapReport`, strict and demand-driven
modes, local sets, and the flat model a clean bind expands to. This module is the Python side of
that call. It reads the caller's Python data into the vocabulary
(:func:`~einheit.form.data.read_data` — a DataFrame row, a list for a tuple, an ``int`` that must
fit 64 bits), hands the model file and the read data to the core, and wraps the answer in an
:class:`Instance` whose node references are this graph's.

The core reads the model from its canonical file; a model's file is encoded once per set of roots
and kept on its graph (a graph only grows, and a node never changes once interned).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from einheit.form import _core, codec
from einheit.form._core import (
    DataDemand,
    DataGapReport,
    DtypeViolation,
    MembershipViolation,
    Obligation,
    ParamDemand,
    SetDemand,
)
from einheit.form.data import Elem, LeafSpec, Violation, read_data
from einheit.form.errors import DataGapError
from einheit.form.flat import Column, FlatModel, Indicator, ObjectiveLevel, Row, Sense, VarType
from einheit.form.graph import Graph
from einheit.form.node import NodeId

__all__ = [
    "BindMode",
    "DataDemand",
    "DataGapReport",
    "DtypeViolation",
    "Instance",
    "MembershipViolation",
    "Obligation",
    "ParamDemand",
    "Pick",
    "Selection",
    "SetDemand",
    "analyze_demand",
    "bind",
    "check_data",
    "core_model",
    "read",
]

#: ``strict`` — every demanded parameter covers its whole declared index set; ``demand`` — only
#: the entries the model's statements actually touch must be covered.
BindMode = Literal["strict", "demand"]

#: Instance name → the formulation it is flattened with.
Selection = Mapping[str, str]


@dataclass(frozen=True, slots=True)
class Pick:
    """One instance's realization and why it was picked."""

    instance: str
    formulation: str
    reason: str
    """``selected`` (the caller's choice), ``when`` (its predicates hold), ``default``, or
    ``available`` (the default is not eligible; this is the first formulation that is)."""
    node: NodeId
    """The instance's ``StructAttach``."""
    relaxes: bool = False
    """The formulation is a declared relaxation: what is solved through it is a bound."""


@dataclass(frozen=True)
class Instance:
    """A model bound to data: the flat model it expands to, and what bind learned on the way."""

    mode: BindMode
    flat: FlatModel
    report: DataGapReport
    """The (clean) report — still worth reading for :attr:`DataGapReport.unused`."""
    defaulted: tuple[tuple[str, int], ...]
    """Per parameter, how many of the entries bind used came from its default."""
    model_fingerprint: str
    sets: tuple[tuple[str, tuple[Elem, ...]], ...]
    """Every demanded set's members as bound, normalized, in model order."""
    params: tuple[tuple[str, tuple[tuple[Elem, float], ...]], ...]
    """Every demanded parameter's supplied entries as bound, normalized, in model order."""
    picks: tuple[Pick, ...] = ()
    """For every attached instance: the formulation bind chose and why."""
    lazies: tuple[tuple[str, str], ...] = ()
    """``(instance, separator id)`` for every lazy cut generator the picks require."""
    references: tuple[tuple[str, NodeId], ...] = ()
    """``(instance, AlgorithmRef)`` for every oracle and cut generator of a picked instance."""
    pricers: tuple[tuple[str, str, str], ...] = ()
    """``(instance, formulation, pricing id)`` for every picked formulation generating columns."""
    inputs: Mapping[str, Mapping[str, object]] = field(
        default_factory=lambda: dict[str, Mapping[str, object]](), compare=False
    )
    """Per picked instance that names an algorithm, its input data by input name — what the
    algorithm receives: a set's members, a parameter's table over its index set (defaults
    applied), a scalar's value."""
    holds: Mapping[NodeId, bool] = field(
        default_factory=lambda: dict[NodeId, bool](), compare=False
    )
    """Per ``AlgorithmRef`` of a picked instance, whether its predicates hold on the data."""

    def _repr_html_(self) -> str:
        from einheit.form.display import instance_html

        return instance_html(self)

    def data_bytes(self) -> bytes:
        """The data file of this bind: what the Rust core reads beside the model file."""
        return codec.encode_data(
            self.model_fingerprint, dict(self.sets), {n: dict(t) for n, t in self.params}
        )

    def data_json(self) -> str:
        """The JSON twin of :meth:`data_bytes`."""
        return codec.encode_data_json(
            self.model_fingerprint, dict(self.sets), {n: dict(t) for n, t in self.params}
        )


# ---------------------------------------------------------------------- the core's model -----

_CACHE_SIZE = 8


@dataclass(frozen=True, slots=True)
class _Core:
    """A model file decoded by the core, the graph's nodes in its order, and its leaves."""

    model: _core.Model
    order: tuple[NodeId, ...]
    leaves: tuple[LeafSpec, ...]
    specs: tuple[str, ...]


def core_model(graph: Graph, roots: Sequence[NodeId]) -> _Core:
    """The core's view of the sub-DAG under ``roots``, encoded once and kept on the graph."""
    key = tuple(roots)
    cache = graph.core_cache
    hit = cache.get(key)
    if hit is not None:
        return cast("_Core", hit)
    model = _core.Model(codec.encode_model(graph, roots))
    found = _Core(model, tuple(graph.reachable(roots)), tuple(model.leaves()), tuple(model.specs()))
    if len(cache) >= _CACHE_SIZE:
        del cache[next(iter(cache))]
    cache[key] = found
    return found


def read(
    core: _Core, data: Mapping[str, object], local: Mapping[str, object] | None = None
) -> tuple[
    list[str],
    dict[str, list[Elem] | None],
    dict[str, tuple[list[tuple[Elem, float]], list[Elem]]],
    list[Violation],
]:
    """The caller's data read for the core: the names, the set and parameter leaves, the dtype
    violations. Generated members of local sets go to the core apart (``bind``'s ``local``)."""
    found = read_data(core.leaves, data, local)
    return found.names, found.sets, found.params, found.violations


def analyze_demand(graph: Graph, roots: Sequence[NodeId]) -> DataDemand:
    """The demand of the sub-DAG under ``roots``: what data it needs, before any exists."""
    return core_model(graph, roots).model.demand()


# ---------------------------------------------------------------------- bind ----------------


def bind(
    graph: Graph,
    roots: Sequence[NodeId],
    data: Mapping[str, object],
    *,
    mode: BindMode,
    select: Selection | None = None,
    runs: Callable[[str], bool] | None = None,
    local: Mapping[str, object] | None = None,
    enforces: Collection[str] = (),
) -> Instance:
    """Bind ``data`` to the sub-DAG under ``roots``; raise :class:`DataGapError` on any gap.

    ``runs(algorithm_id)`` says which lazy separators and pricing algorithms the caller will run
    in a cut or column loop; without it no formulation needing one is picked. ``local`` holds the
    members generated so far for local sets, by name; a local set it does not name is empty.
    ``enforces`` names the constraint kinds the solver enforces natively (``"indicator"``); a
    formulation stating one it does not is never picked.
    """
    report, instance = _run(graph, roots, data, mode, select, runs, local, enforces)
    if instance is None:
        raise DataGapError(report)
    return instance


def check_data(
    graph: Graph,
    roots: Sequence[NodeId],
    data: Mapping[str, object],
    *,
    mode: BindMode,
    select: Selection | None = None,
    enforces: Collection[str] = (),
) -> DataGapReport:
    """The gap report for ``data``, without raising — the agent loop's read."""
    return _run(graph, roots, data, mode, select, enforces=enforces)[0]


def _run(
    graph: Graph,
    roots: Sequence[NodeId],
    data: Mapping[str, object],
    mode: BindMode,
    select: Selection | None,
    runs: Callable[[str], bool] | None = None,
    local: Mapping[str, object] | None = None,
    enforces: Collection[str] = (),
) -> tuple[DataGapReport, Instance | None]:
    core = core_model(graph, roots)
    read = read_data(core.leaves, data, local)
    runnable = {spec for spec in core.specs if runs is not None and runs(spec)}
    report, bound = core.model.bind(
        names=read.names,
        sets=read.sets,
        params=read.params,
        violations=read.violations,
        local=read.local,
        mode=mode,
        select=dict(select or {}),
        runs=runnable,
        indicators="indicator" in enforces,
    )
    if bound is None:
        return report, None
    order = core.order
    picks = tuple(
        Pick(instance, formulation, reason, order[node], relaxes)
        for instance, formulation, reason, node, relaxes in bound["picks"]
    )
    return report, Instance(
        mode=mode,
        flat=_flat(bound["flat"]),
        report=report,
        defaulted=tuple(bound["defaulted"]),
        model_fingerprint=core.model.fingerprint,
        sets=tuple((name, tuple(members)) for name, members in bound["sets"]),
        params=tuple((name, tuple(entries)) for name, entries in bound["params"]),
        picks=picks,
        lazies=tuple(bound["lazies"]),
        references=tuple((instance, order[ref]) for instance, ref in bound["references"]),
        pricers=tuple(bound["pricers"]),
        inputs=bound["inputs"],
        holds={order[ref]: held for ref, held in bound["holds"]},
    )


def _row(raw: _core.RowTuple) -> Row:
    name, coeffs, lo, hi, family, key = raw
    return Row(name, tuple(coeffs), lo, hi, family, key)


def _flat(raw: _core.FlatTuple) -> FlatModel:
    columns, rows, sense, objective, offset, indicators, secondary = raw
    return FlatModel(
        columns=tuple(
            Column(name, var, key, lb, ub, cast("VarType", vtype))
            for name, var, key, lb, ub, vtype in columns
        ),
        rows=tuple(_row(r) for r in rows),
        sense=cast("Sense", sense),
        objective=tuple(objective),
        offset=offset,
        indicators=tuple(Indicator(column, active, _row(r)) for column, active, r in indicators),
        secondary=tuple(
            ObjectiveLevel(priority, cast("Sense", level_sense), tuple(level), level_offset)
            for priority, level_sense, level, level_offset in secondary
        ),
    )
