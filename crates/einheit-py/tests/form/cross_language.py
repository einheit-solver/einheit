"""The cross-language fixtures — models, their data, the flat model, and an independent optimum.

Each fixture is written under ``crates/einheit/tests/form/fixtures/<name>/`` as three files the Rust
reader's tests consume without any Python: ``model.efm`` (the canonical model file), ``data.efd``
(the data file of a clean bind), and ``expected.cbor`` — the flat model this frontend produced,
entry for entry, plus the model's optimum. The Rust flattener must reproduce the flat model *bit for
bit* and einheit must solve it to the optimum.

The optimum never comes from einheit — that would test einheit against itself. It was derived by
hand, or by the exact rational reference solver einheit_form had until its harness moved onto
einheit; each is written beside its fixture below.

A fixture with structures also names its **selection**, and ``expected.cbor`` carries it with the
picks the frontend made, so the reader must pick the same formulations.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from einheit.form import FlatModel, Graph, Model, NodeId, NodeKind
from einheit.form.bind import Pick
from einheit.form.cbor import SELF_DESCRIBE, Tagged, dumps
from einheit.form.codec import encode_data, encode_model, fingerprint
from einheit.form.library import (
    BestSubsetSelection,
    Cardinality,
    Circuit,
    Distance,
    FacilityLocation,
    Implication,
    IndexedImplication,
    Knapsack,
    LotSizing,
    NetworkFlow,
    PiecewiseLinear,
)
from einheit.form.solve import structure_model
from einheit.form.structure import Algorithm, Formulation, Input, Port, Structure, formulation
from fixtures import network_flow, network_flow_data

CRATE_TESTS = Path(__file__).resolve().parents[3] / "einheit" / "tests" / "form"
FIXTURE_ROOT = CRATE_TESTS / "fixtures"
INVALID_ROOT = CRATE_TESTS / "invalid"


@dataclass(frozen=True)
class Fixture:
    name: str
    build: Callable[[], Model]
    data: dict[str, object]
    optimum: float
    """Derived independently of einheit: by hand, or by the exact rational reference solver
    einheit_form had until its harness moved onto einheit, and kept here since."""
    select: dict[str, str] | None = None
    enforces: tuple[str, ...] = ()
    structure: type[Structure] | None = None
    """A structure the model attaches, written beside it as ``structure.efm`` (its template's own
    file): the Rust builder's tests attach it as the Python model did."""
    """What the consumer enforces natively; the Rust test flattens for the same consumer."""


def _knapsack() -> Model:
    m = Model("knapsack")
    items = m.set("Items")
    value = m.param("v", index=items)
    weight = m.param("w", index=items, dtype="int")
    capacity = m.param("C")
    pick = m.var("x", index=items, vtype="bin")
    i = items.element()
    m.add(m.sum(i, weight[i] * pick[i]) <= capacity, name="capacity")
    m.maximize(m.sum(i, value[i] * pick[i]))
    return m


def _lexicographic() -> Model:
    """Two objective levels over one shared capacity: ``x`` first, then ``y``. Weighted by 1 and
    2 at one priority the same objectives would pick ``y = C`` instead."""
    m = Model("lexicographic")
    capacity = m.param("C")
    x = m.var("x", vtype="int", lb=0, ub=10)
    y = m.var("y", vtype="int", lb=0, ub=10)
    m.add(x + y <= capacity, name="capacity")
    m.maximize(x, priority=2)
    m.maximize(y, priority=1)
    return m


def _transport() -> Model:
    # The per-axis index form x[s, d] over a plain product (no subset).
    m = Model("transport")
    supply_at, demand_at = m.set("S"), m.set("D")
    routes = m.productset(s=supply_at, d=demand_at)
    supply = m.param("supply", index=supply_at)
    demand = m.param("demand", index=demand_at)
    cost = m.param("cost", index=routes)
    ship = m.var("x", index=routes, vtype="int", ub=5.0)
    s, d = supply_at.element(), demand_at.element()
    m.add(m.forall(s, m.sum(d, ship[s, d]) <= supply[s], name="supply"))
    m.add(m.forall(d, m.sum(s, ship[s, d]) >= demand[d], name="demand"))
    r = routes.element()
    m.minimize(m.sum(r, cost[r] * ship[r]))
    return m


def _features() -> Model:
    # Scalars, a union and an intersection, a filter over parameter values, a literal, an int
    # parameter, a default that reads a scalar parameter, division, negation, unnamed rows, and a
    # maximized objective with a constant.
    m = Model("features")
    left, right = m.set("I"), m.set("J")
    either, both = m.union(left, right), m.intersect(left, right)
    weight = m.param("w", index=either)
    big = m.param("big")
    limit = m.param("lim", index=either, default=big * 2)
    ceiling = m.param("k", index=both, dtype="int")
    x = m.var("x", index=either, vtype="int", ub=3.0)
    y = m.var("y", index=both, vtype="bin")
    z = m.var("z", vtype="int", lb=-2.0, ub=2.0)
    e = either.element()
    m.add(m.forall(e, x[e] <= limit[e], name="lim"))
    f = either.element()
    heavy = either.where(f, weight[f] >= 2)
    h = heavy.element()
    m.add(m.sum(h, x[h], over=heavy) <= big)
    b = both.element()
    m.add(m.forall(b, 2 * y[b] <= ceiling[b] / 2 + z, name="pair"))
    m.add(x[either["a"]] >= 1, name="pin")
    m.add(-z <= 1)
    g, c = either.element(), both.element()
    m.maximize(m.sum(g, weight[g] * x[g]) + m.sum(c, y[c]) - z + 7)
    return m


def _curve() -> Model:
    # A zig-zag cost curve: the cheapest point at or right of x = 1.5 is on the falling segment.
    m = Model("curve")
    curve = m.add(PiecewiseLinear(), name="curve")
    m.add(curve.x >= 1.5, name="at_least")
    m.minimize(curve.y)
    return m


_CURVE_DATA: dict[str, object] = {
    "curve.points": ["a", "b", "c", "d"],
    "curve.segments": [("a", "b"), ("b", "c"), ("c", "d")],
    "curve.at": {"a": 0, "b": 1, "c": 2, "d": 4},
    "curve.height": {"a": 3, "b": 5, "c": 1, "d": 2},
}


def _tour() -> Model:
    m = Model("tour")
    tour = m.add(Circuit(), name="tour")
    m.minimize(tour.total)
    return m


def _packing() -> Model:
    # Knapsack names an algorithm and a cut generator; a flat model's reader resolves neither,
    # so it flattens the MIP formulation — the references ride along in the artifact.
    m = Model("packing")
    k = m.add(Knapsack(), name="k")
    m.maximize(k.total)
    return m


class VersionedKnapsack(Knapsack):
    """Knapsack whose references require releases, one of them a plugin's."""

    dp = Algorithm("einheit.knapsack_dp", version=">=0.5")
    acme = Algorithm("acme.knapsack", version=">=2, <3")


class AcmeKnapsack(Knapsack):
    """Knapsack whose second oracle is a plugin's: the core's tests resolve it in a registry of
    their own, without einheit's."""

    acme = Algorithm("acme.knapsack_dp")


def _versioned() -> Model:
    # The references carry version requirements; a reader that resolves nothing reads past them.
    m = Model("versioned")
    k = m.add(VersionedKnapsack(), name="k")
    m.maximize(k.total)
    return m


_RING = [f"r{i}" for i in range(8)]
_RING_ARCS = [(a, b) for a, b in zip(_RING, [*_RING[1:], _RING[0]], strict=True)] + [
    ("r0", "r4"),
    ("r4", "r0"),
    ("r2", "r6"),
    ("r6", "r2"),
]


def _implication() -> Model:
    m = Model("implication")
    imp = m.add(IndexedImplication(), name="imp")
    m.add(imp.on == 1, name="switched_on")
    i = m.set("imp.items").element()
    m.maximize(m.sum(i, imp.v[i]))
    return m


def _flow_given() -> Model:
    """NetworkFlow's flow port given the model's own variable: substituted, never duplicated."""
    m = Model("flow-given")
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    cap = m.param("cap", index=arcs)
    ship = m.var("ship", index=arcs)
    a = arcs.element()
    m.add(m.forall(a, ship[a] <= cap[a], name="capacity"))
    net = m.add(NetworkFlow(nodes=nodes, arcs=arcs, flow=ship), name="net")
    m.minimize(net.total)
    return m


def _flow_shared() -> Model:
    """A second instance's port given the first's: the argument is a Port, and neither reader may
    take it for the second instance's own (it is flattened once, as the first's)."""
    m = Model("flow-shared")
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    first = m.add(NetworkFlow(nodes=nodes, arcs=arcs), name="first")
    second = m.add(NetworkFlow(nodes=nodes, arcs=arcs, flow=first.flow), name="second")
    m.minimize(first.total + second.total)
    return m


_FLOW_GIVEN_DATA: dict[str, object] = {
    "Nodes": ["a", "b", "c"],
    "Arcs": [("a", "b"), ("b", "c"), ("a", "c")],
    "cap": {("a", "b"): 1.0, ("b", "c"): 9.0, ("a", "c"): 9.0},
    "net.cost": {("a", "b"): 1.0, ("b", "c"): 1.0, ("a", "c"): 3.0},
    "net.balance": {"a": -2.0, "b": 0.0, "c": 2.0},
}


def _implication_expr() -> Model:
    """Implication over expressions: its ports substituted, its implied range inlined."""
    m = Model("implication-expr")
    x, y = m.var("x", ub=4.0), m.var("y", ub=3.0)
    b = m.var("b", ub=1.0, vtype="bin")
    m.add(x + y >= 2, name="need")
    m.add(Implication(lhs=b, rhs=x + 2 * y <= 5, bound=5))
    m.maximize(x + y + 4 * b)
    return m


def _implication_native() -> Model:
    """Implications only a solver enforcing indicators realizes: ``imp``'s row ``4 - x + y`` has
    no upper bound, and ``cap`` cannot be on together with it."""
    m = Model("implication-native")
    b, c = m.var("b", ub=1.0, vtype="bin"), m.var("c", ub=1.0, vtype="bin")
    x, y = m.var("x"), m.var("y")
    m.add(Implication(lhs=b, rhs=x - y >= 4), name="imp")
    m.add(Implication(lhs=c, rhs=x + y <= 3), name="cap")
    m.maximize(10 * b + 2 * c - x - y)
    return m


def _cardinality_native() -> Model:
    """At most two of four free variables nonzero, each implication native."""
    m = Model("cardinality-native")
    items = m.set("I")
    v = m.var("v", index=items, lb=-math.inf)
    w = m.param("w", index=items)
    m.add(Cardinality(items=items, k=2, x=v), name="card")
    m.add(m.forall(items, lambda i: v[i] <= w[i]), name="cap")
    m.add(m.forall(items, lambda i: v[i] >= -w[i]), name="floor")
    m.maximize(m.sum(items, lambda i: v[i]))
    return m


def _difference() -> Model:
    """A - B and e.within(B): both readers must keep exactly the allowed arcs."""
    m = Model("difference")
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    forbidden = m.subset(arcs, "Forbidden")
    preferred = m.subset(arcs, "Preferred")
    length = m.param("length", index=arcs)
    x = m.var("x", index=arcs, ub=1.0)
    allowed = arcs - forbidden
    m.add(m.forall(allowed, lambda a: x[a] >= 0.5, name="use"))
    m.add(m.forall(arcs.where(lambda a: a.within(preferred)), lambda a: x[a] <= 0.75, name="cap"))
    m.minimize(m.sum(allowed, lambda a: length[a] * x[a]))
    return m


def _vector_cost() -> Model:
    """An indexed cost port, weighed per element by the root objective."""
    from test_vector_cost import Stock

    m = Model("vector-cost")
    lots = m.add(Stock(), name="lots")
    periods = m.set("lots.periods")
    discount = m.param("discount", index=periods)
    m.minimize(m.sum(periods, lambda t: discount[t] * lots.cost[t]))
    return m


def _distance() -> Model:
    m = Model("distance")
    d = m.add(Distance(), name="d")
    m.add(d.a == 2, name="a")
    m.add(d.b == 7, name="b")
    m.minimize(d.value)
    return m


def _facility_location() -> Model:
    """FacilityLocation unasked: its disaggregated formulation's when= (a count of links) holds."""
    m = Model("facility-location")
    fl = m.add(FacilityLocation(), name="fl")
    m.minimize(fl.total)
    return m


def _lot_sizing() -> Model:
    """LotSizing's per-period cost ports, weighed equally; the facility-location formulation
    builds a product of the periods inside the structure and filters it twice."""
    m = Model("lot-sizing")
    lots = m.add(LotSizing(), name="lots")
    m.minimize(m.sum(m.set("lots.periods"), lambda t: lots.cost[t]))
    return m


def _best_subset() -> Model:
    """A structure nested in a formulation, handed the parent's optional input."""
    m = Model("best-subset")
    fit = m.add(BestSubsetSelection(), name="fit")
    m.minimize(fit.loss)
    return m


class Hedge(Structure):
    """``x ≤ 4``, exactly through an optional ``limit`` or through ``doubled``, and a declared
    relaxation ``loose`` (``x ≤ 10``) listed first. With no ``limit`` the default is not eligible,
    and the first eligible formulation must be ``doubled``: a relaxation is never picked unasked."""

    x = Port.scalar(ub=20.0)
    limit = Input.scalar(optional=True)

    @formulation(relaxes=True)
    def loose(self, f: Formulation) -> None:
        f.add(self.x <= 10, name="loose")

    @formulation(default=True)
    def given(self, f: Formulation) -> None:
        f.add(self.x <= self.limit, name="given")

    @formulation
    def doubled(self, f: Formulation) -> None:
        f.add(2 * self.x <= 8, name="doubled")


def _hedge() -> Model:
    m = Model("relaxation")
    h = m.add(Hedge(), name="h")
    m.maximize(h.x)
    return m


FIXTURES: tuple[Fixture, ...] = (
    # flow: two units a→c; the two-hop path costs 1 + 1 but its first arc carries 1 unit, so one
    # unit goes a→b→c (2) and one a→c (3): optimum 5 — no cheaper split exists since every unit
    # costs at least 2 and the capacity forces one onto the cost-3 arc.
    Fixture("flow", network_flow, network_flow_data(), 5.0),
    # A port given the model's variable reads it: no port column, no coupling row, in both readers.
    Fixture("flow-given", _flow_given, _FLOW_GIVEN_DATA, 5.0),
    Fixture(
        "flow-shared",
        _flow_shared,
        {
            "Nodes": ["a", "b", "c"],
            "Arcs": [("a", "b"), ("b", "c"), ("a", "c")],
            "first.cost": {("a", "b"): 1.0, ("b", "c"): 1.0, ("a", "c"): 3.0},
            "first.balance": {"a": -2.0, "b": 0.0, "c": 2.0},
            "first.capacity": {("a", "b"): 1.0},
            "second.cost": {("a", "b"): 0.0, ("b", "c"): 2.0, ("a", "c"): 1.0},
            "second.balance": {"a": -2.0, "b": 0.0, "c": 2.0},
        },
        8.0,
    ),
    Fixture(
        "knapsack",
        _knapsack,
        {
            "Items": ["a", "b", "c", "d", "e", "f"],
            "v": {"a": 10, "b": 13, "c": 7, "d": 8, "e": 4.5, "f": 9},
            "w": {"a": 5, "b": 7, "c": 3, "d": 4, "e": 2, "f": 5},
            "C": 14,
        },
        29.5,
    ),
    # Lexicographic: x is maximized first (10), then y with x held at 10 (0). The first level's
    # optimum is the fixture's; the second level's is in the expected file's `secondary`.
    Fixture("lexicographic", _lexicographic, {"C": 10}, 10.0),
    Fixture(
        "transport",
        _transport,
        {
            "S": ["north", "south"],
            "D": [1, 2, 3],
            "supply": {"north": 5, "south": 4},
            "demand": {1: 3, 2: 2, 3: 3},
            "cost": {
                ("north", 1): 2,
                ("north", 2): 4,
                ("north", 3): 5,
                ("south", 1): 3,
                ("south", 2): 1,
                ("south", 3): 7,
            },
        },
        24.0,
    ),
    Fixture(
        "features",
        _features,
        {
            "I": [1, 2, "a"],
            "J": ["a", 2, 3],
            "w": {1: 1.5, 2: 3, "a": 2, 3: 0.5},
            "big": 4,
            "lim": {1: 1, "a": 2},
            "k": {2: 3, "a": 1},
        },
        21.0,
    ),
    Fixture("curve", _curve, _CURVE_DATA, 1.0),
    Fixture("curve-choice", _curve, _CURVE_DATA, 1.0, {"curve": "multiple_choice"}),
    # The hull reads no big-M bound, so the data leaves it out: the reader must not demand it.
    Fixture(
        "implication-hull",
        _implication,
        {
            "imp.items": ["p", "q"],
            "imp.coef": {"p": 2, "q": 1},
            "imp.rhs": 3,
            "imp.low": {"p": -1, "q": 0},
            "imp.high": {"p": 4, "q": 2},
        },
        2.5,
        {"imp": "hull"},
    ),
    # The hull states no when=, so unasked both readers must keep the default big-M encoding.
    Fixture(
        "implication",
        _implication,
        {
            "imp.items": ["p", "q"],
            "imp.coef": {"p": 2, "q": 1},
            "imp.rhs": 3,
            "imp.low": {"p": -1, "q": 0},
            "imp.high": {"p": 4, "q": 2},
            "imp.bound": 7,
        },
        2.5,
    ),
    # No big-M bound: big_m is not eligible, so both readers must fall back to the hull.
    Fixture(
        "implication-available",
        _implication,
        {
            "imp.items": ["p", "q"],
            "imp.coef": {"p": 2, "q": 1},
            "imp.rhs": 3,
            "imp.low": {"p": -1, "q": 0},
            "imp.high": {"p": 4, "q": 2},
        },
        2.5,
    ),
    Fixture(
        "difference",
        _difference,
        {
            "Nodes": ["u", "v", "w"],
            "Arcs": [("u", "v"), ("u", "w"), ("v", "w"), ("w", "u")],
            "Forbidden": [("u", "w")],
            "Preferred": [("v", "w"), ("w", "u")],
            "length": {("u", "v"): 1, ("u", "w"): 5, ("v", "w"): 2, ("w", "u"): 3},
        },
        3.0,
    ),
    Fixture(
        "vector-cost",
        _vector_cost,
        {
            "lots.periods": ["p1", "p2", "p3"],
            "lots.follows": [("p1", "p2"), ("p2", "p3")],
            "lots.demand": {"p1": 20, "p2": 50, "p3": 10},
            "lots.setup": {"p1": 90, "p2": 90, "p3": 90},
            "lots.hold": {"p1": 1.5, "p2": 1.5, "p3": 1.5},
            "discount": {"p1": 1.0, "p2": 0.95, "p3": 0.9},
        },
        189.75,
    ),
    Fixture("distance-split", _distance, {}, 5.0, {"d.via_abs.abs": "split"}),
    Fixture("implication-expr", _implication_expr, {}, 8.5),
    # Five breakpoints satisfy multiple_choice's when=, so both readers must prefer it unasked.
    Fixture(
        "curve-long",
        _curve,
        {
            "curve.points": ["a", "b", "c", "d", "e"],
            "curve.segments": [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")],
            "curve.at": {"a": 0, "b": 1, "c": 2, "d": 4, "e": 5},
            "curve.height": {"a": 3, "b": 5, "c": 1, "d": 2, "e": 0},
        },
        0.0,
    ),
    # Eight nodes satisfy DFJ's when=, but DFJ needs lazy cuts and a flat model has no cut loop:
    # both readers must keep the default MTZ.
    Fixture(
        "circuit-lazy",
        _tour,
        {
            "tour.nodes": _RING,
            "tour.arcs": _RING_ARCS,
            "tour.length": {a: 1 + (i % 3) for i, a in enumerate(_RING_ARCS)},
            "tour.start": ["r0"],
        },
        15.0,
    ),
    # Two cheap 2-cycles (a⇄b, c⇄d at 1, every other arc 10) meet every degree row at 4, so the
    # degree rows alone end in subtours, and only the lazy subtour cuts force one tour. A tour of
    # four nodes uses at most two cheap arcs, one of each pair, and two bridges: 1 + 1 + 10 + 10.
    Fixture(
        "circuit-subtours",
        _tour,
        {
            "tour.nodes": ["a", "b", "c", "d"],
            "tour.arcs": [(u, v) for u in "abcd" for v in "abcd" if u != v],
            "tour.length": {
                (u, v): 1 if {u, v} in ({"a", "b"}, {"c", "d"}) else 10
                for u in "abcd"
                for v in "abcd"
                if u != v
            },
            "tour.start": ["a"],
        },
        22.0,
    ),
    Fixture(
        "facility-location",
        _facility_location,
        {
            "fl.facilities": ["f0", "f1"],
            "fl.customers": ["c0", "c1", "c2"],
            "fl.links": [("f0", "c0"), ("f0", "c1"), ("f1", "c1"), ("f1", "c2"), ("f0", "c2")],
            "fl.fixed": {"f0": 12, "f1": 7},
            "fl.capacity": {"f0": 6, "f1": 5},
            "fl.demand": {"c0": 3, "c1": 0, "c2": 4},
            "fl.unit": {
                ("f0", "c0"): 1,
                ("f0", "c1"): 2,
                ("f1", "c1"): 1,
                ("f1", "c2"): 2,
                ("f0", "c2"): 3,
            },
        },
        30.0,
    ),
    # One finite capacity among infinite defaults, over the facility-location formulation.
    Fixture(
        "lot-sizing-fl",
        _lot_sizing,
        {
            "lots.periods": ["t1", "t2", "t3"],
            "lots.rank": {"t1": 1, "t2": 2, "t3": 3},
            "lots.demand": {"t1": 2, "t2": 0, "t3": 5},
            "lots.setup": {"t1": 9, "t2": 4, "t3": 8},
            "lots.hold": {"t1": 1, "t2": 2, "t3": 0},
            "lots.capacity": {"t2": 3},
        },
        17.0,
        {"lots": "facility_location"},
    ),
    Fixture(
        "best-subset",
        _best_subset,
        {
            "fit.rows": ["r0", "r1", "r2"],
            "fit.features": ["x0", "x1"],
            "fit.entries": [("r0", "x0"), ("r1", "x0"), ("r1", "x1"), ("r2", "x1")],
            "fit.value": {("r0", "x0"): 1, ("r1", "x0"): 2, ("r1", "x1"): -1, ("r2", "x1"): 3},
            "fit.target": {"r0": 2, "r1": 3, "r2": -3},
            "fit.k": 1,
            "fit.bound": {"x0": 5, "x1": 5},
        },
        3.5,
    ),
    Fixture("relaxation", _hedge, {}, 4.0),
    Fixture("relaxation-selected", _hedge, {}, 10.0, {"h": "loose"}),
    Fixture(
        "knapsack-versioned",
        _versioned,
        {
            "k.items": ["a", "b", "c"],
            "k.value": {"a": 6, "b": 5, "c": 4},
            "k.weight": {"a": 4, "b": 3, "c": 2},
            "k.capacity": 5,
        },
        9.0,
    ),
    # b = 1 forces x - y ≥ 4, which c = 1's x + y ≤ 3 rules out, so b = 1, c = 0 gives
    # 10 - x - y ≤ 6 (x = 4, y = 0); b = 0 gives at most 2.
    Fixture("implication-native", _implication_native, {}, 6.0, enforces=("indicator",)),
    # Two of v ≤ w nonzero: the largest bounds, 5 and 4.
    Fixture(
        "cardinality-native",
        _cardinality_native,
        {"I": ["a", "b", "c", "d"], "w": {"a": 3, "b": 5, "c": 4, "d": 1}},
        9.0,
        enforces=("indicator",),
    ),
    Fixture(
        "knapsack-refs",
        _packing,
        {
            "k.items": ["a", "b", "c", "d"],
            "k.value": {"a": 6, "b": 5, "c": 4, "d": 3},
            "k.weight": {"a": 4, "b": 3, "c": 2, "d": 2},
            "k.capacity": 6,
        },
        10.0,
    ),
    # One structure on its own, as solve_structure builds it: the core's oracle and trust-boundary
    # tests read it. a + c (weight 6) is worth 10.
    Fixture(
        "knapsack-structure",
        lambda: structure_model(Knapsack),
        {
            "s.items": ["a", "b", "c", "d"],
            "s.value": {"a": 6, "b": 5, "c": 4, "d": 3},
            "s.weight": {"a": 4, "b": 3, "c": 2, "d": 2},
            "s.capacity": 6,
        },
        10.0,
        structure=Knapsack,
    ),
    Fixture(
        "knapsack-acme",
        lambda: structure_model(AcmeKnapsack),
        {
            "s.items": ["a", "b", "c", "d"],
            "s.value": {"a": 6, "b": 5, "c": 4, "d": 3},
            "s.weight": {"a": 4, "b": 3, "c": 2, "d": 2},
            "s.capacity": 6,
        },
        10.0,
    ),
)


def enumerate_optimum(flat: FlatModel) -> float:
    """The optimum of an all-integer model with finite boxes, by trying every point."""
    boxes: list[range] = []
    for column in flat.columns:
        if column.vtype == "cont" or not (math.isfinite(column.lb) and math.isfinite(column.ub)):
            raise ValueError(f"{column.name} cannot be enumerated")
        boxes.append(range(math.ceil(column.lb), math.floor(column.ub) + 1))
    best: float | None = None
    for point in itertools.product(*boxes):
        x = [float(v) for v in point]
        if flat.max_violation(x) > 1e-9:
            continue
        value = flat.objective_value(x)
        if best is None or (value > best if flat.sense == "max" else value < best):
            best = value
    if best is None:
        raise ValueError("the model is infeasible")
    return best


def expected_bytes(
    flat: FlatModel,
    optimum: float,
    select: dict[str, str],
    picks: tuple[Pick, ...],
    enforces: tuple[str, ...] = (),
) -> bytes:
    """The flat model, its optimum, and the selection with its picks, as the Rust tests read
    them — and what the consumer enforces, so they flatten for the same one."""
    body = {
        "select": dict(select),
        "enforces": list(enforces),
        "picks": [[p.instance, p.formulation] for p in picks],
        "columns": [[c.name, c.var, c.lb, c.ub, c.vtype] for c in flat.columns],
        "rows": [[r.name, [[col, coef] for col, coef in r.coeffs], r.lo, r.hi] for r in flat.rows],
        "sense": flat.sense,
        "objective": [[col, coef] for col, coef in flat.objective],
        "offset": flat.offset,
        "indicators": [
            [
                i.row.name,
                i.column,
                i.active,
                [[col, coef] for col, coef in i.row.coeffs],
                i.row.lo,
                i.row.hi,
            ]
            for i in flat.indicators
        ],
        "optimum": optimum,
    }
    if flat.secondary:
        body["secondary"] = [
            [
                level.priority,
                level.sense,
                [[col, coef] for col, coef in level.objective],
                level.offset,
            ]
            for level in flat.secondary
        ]
    # Its own tag: a flat file holds exactly the flat model, and this holds more.
    return dumps(Tagged(SELF_DESCRIBE, ["einheit_form/expected", 1, body]))


def render(fixture: Fixture) -> dict[str, bytes]:
    """The files of one fixture."""
    model = fixture.build()
    select = fixture.select or {}
    inst = model.bind(fixture.data, select=select, enforces=fixture.enforces)
    optimum = fixture.optimum
    files = {
        "model.efm": model.to_bytes(),
        "data.efd": inst.data_bytes(),
        "expected.cbor": expected_bytes(inst.flat, optimum, select, inst.picks, fixture.enforces),
    }
    if fixture.structure is not None:
        files["structure.efm"] = fixture.structure.to_bytes()
    return files


def open_declaration() -> tuple[Graph, tuple[NodeId, ...]]:
    """``x ≤ 1`` for every ``n``, with ``x`` declared over ``{m ∈ N : m == n}`` — a declaration
    that reads the enclosing family's binder. Hygienic, and invalid: only a hand-written file can
    hold it, which is why it is built on the graph rather than through the builder."""
    g = Graph()
    nodes = g.intern(NodeKind.SET_DECL, (), {"name": "N"})
    inner, outer = g.bound_sym(0), g.bound_sym(1)
    pred = g.intern(NodeKind.REL, (inner, outer), {"op": "eq"})
    domain = g.intern(NodeKind.SET_FILTER, (nodes, pred))
    decl = g.intern(
        NodeKind.VAR_DECL, (domain,), {"name": "x", "vtype": "cont", "lb": 0.0, "ub": 1.0}
    )
    access = g.intern(NodeKind.VAR_ACCESS, (decl, inner))
    rel = g.intern(
        NodeKind.REL, (access, g.intern(NodeKind.CONST, (), {"value": 1.0})), {"op": "le"}
    )
    return g, (g.intern(NodeKind.CONSTRAINT_FAM, (nodes, rel)),)


def render_invalid() -> dict[str, dict[str, bytes]]:
    """Files a reader must refuse, by folder: each is canonical CBOR, intact, and wrong."""
    graph, roots = open_declaration()
    data = encode_data(fingerprint(graph, roots), {"N": ("a", "b")}, {})
    return {"open-declaration": {"model.efm": encode_model(graph, roots), "data.efd": data}}
