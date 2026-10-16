"""Structures: declaration, attachment, selection, cost ports, nesting.

The worked example is the spec's own (§7.2): a network flow whose arc flows and total cost are
ports, attached into a parent that couples to it only through them.
"""

from __future__ import annotations

import pytest

from einheit import solve
from einheit.form import (
    DataGapError,
    Model,
    NameCollisionError,
    NodeKind,
    SchemaError,
    TypeMismatchError,
    library,
)
from einheit.form.errors import CostPortSignError
from einheit.form.library import Abs, Distance, Implication, IndexedImplication
from einheit.form.structure import (
    Formulation,
    Input,
    Port,
    Structure,
    StructureCall,
    formulation,
)


class NetworkFlow(Structure):
    nodes = Input.set()
    arcs = Input.subset(tail="nodes", head="nodes")
    cost = Input.param("arcs")
    balance = Input.param("nodes")
    flow = Port.var("arcs")
    total = Port.cost()

    @formulation(default=True)
    def arc_based(self, f: Formulation) -> None:
        n, a, b = self.nodes.element(), self.arcs.element(), self.arcs.element()
        inflow = f.sum(a, self.flow[a], over=self.arcs.where(a, a.head == n))
        outflow = f.sum(b, self.flow[b], over=self.arcs.where(b, b.tail == n))
        f.add(f.forall(n, inflow - outflow == self.balance[n], name="conserve"))
        c = self.arcs.element()
        f.charge(self.total, f.sum(c, self.cost[c] * self.flow[c]))


def _freight() -> tuple[Model, NetworkFlow]:
    m = Model("freight")
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    cap = m.param("cap", index=arcs)
    nf = m.add(NetworkFlow(nodes=nodes, arcs=arcs), name="freight")
    a = arcs.element()
    m.add(m.forall(a, nf.flow[a] <= cap[a], name="capacity"))
    m.minimize(nf.total)
    return m, nf


def _freight_data() -> dict[str, object]:
    return {
        "Nodes": ["a", "b", "c"],
        "Arcs": [("a", "b"), ("b", "c"), ("a", "c")],
        "cap": {("a", "b"): 1.0, ("b", "c"): 9.0, ("a", "c"): 9.0},
        "freight.cost": {("a", "b"): 1.0, ("b", "c"): 1.0, ("a", "c"): 3.0},
        "freight.balance": {"a": -2.0, "b": 0.0, "c": 2.0},
    }


# ---------------------------------------------------------------------- declaration --------


def test_a_declaration_is_interface_plus_one_fragment_per_formulation() -> None:
    graph, decl = NetworkFlow.declaration()
    kinds = [graph.node(c).kind for c in graph.node(decl).children]
    assert kinds == [
        NodeKind.SET_DECL,
        NodeKind.SET_SUBSET,
        NodeKind.PARAM_DECL,
        NodeKind.PARAM_DECL,
        NodeKind.PORT,
        NodeKind.PORT,
        NodeKind.FORMULATION,
    ]
    assert NetworkFlow.formulations() == ("arc_based",)


def test_a_structure_file_round_trips() -> None:
    from einheit.form.codec import decode_model, encode_model

    data = NetworkFlow.to_bytes()
    graph, roots = decode_model(data)
    assert encode_model(graph, roots) == data


def test_a_structure_without_a_formulation_is_refused() -> None:
    with pytest.raises(SchemaError, match="at least one MIP formulation"):

        class Empty(Structure):  # pyright: ignore[reportUnusedClass]
            items = Input.set()


def test_two_defaults_are_refused() -> None:
    with pytest.raises(SchemaError, match="2 formulations as the default"):

        class Twice(Structure):  # pyright: ignore[reportUnusedClass]
            x = Port.scalar()

            @formulation(default=True)
            def one(self, f: Formulation) -> None:
                f.add(self.x <= 1)

            @formulation(default=True)
            def two(self, f: Formulation) -> None:
                f.add(self.x <= 1)


def test_a_formulation_has_no_objective_and_declares_no_data() -> None:
    with pytest.raises(TypeMismatchError, match="charge"):

        class Objective(Structure):  # pyright: ignore[reportUnusedClass]
            x = Port.scalar()

            @formulation
            def only(self, f: Formulation) -> None:
                f.minimize(self.x)

    with pytest.raises(TypeMismatchError, match="Input"):

        class Data(Structure):  # pyright: ignore[reportUnusedClass]
            x = Port.scalar()

            @formulation
            def only(self, f: Formulation) -> None:
                f.param("p")


def test_calling_a_structure_builds_a_value_that_add_splices() -> None:
    call = NetworkFlow()
    assert isinstance(call, StructureCall) and call.structure is NetworkFlow
    handle = Model().add(call, name="net")
    assert isinstance(handle, NetworkFlow)


def test_an_unnamed_instance_is_named_after_its_structure() -> None:
    m = Model()
    first, second = m.add(Abs()), m.add(Abs())
    m.add(first.x == 1)
    m.add(second.x == 2)
    m.add(Abs(), name="abs3")
    m.minimize(first.value + second.value)
    names = [c.name for c in m.bind({}).flat.columns]
    assert "abs1.x" in names and "abs2.x" in names
    assert m.add(Abs()).x.graph is m.graph  # the next free name: abs4
    assert "abs4.x" in [c.name for c in m.bind({}).flat.columns]


# ---------------------------------------------------------------------- attachment ---------


def test_attaching_splices_the_structure_into_the_parent() -> None:
    m, _ = _freight()
    flat = m.bind(_freight_data()).flat
    names = [c.name for c in flat.columns]
    assert names == ["freight.flow[a,b]", "freight.flow[b,c]", "freight.flow[a,c]", "freight.total"]
    rows = {r.name for r in flat.rows}
    assert "freight.arc_based.conserve[a]" in rows
    assert "freight.arc_based.charge" in rows
    assert "capacity[a,b]" in rows
    # The same flow network as the M1 fixture: one unit over the capacitated path, one direct.
    assert flat.solve().objective == pytest.approx(5.0)


def test_an_unbound_input_becomes_the_instances_own_leaf() -> None:
    m, _ = _freight()
    demanded = {p.name for p in m.demand().params}
    assert demanded == {"cap", "freight.cost", "freight.balance"}
    assert {s.name for s in m.demand().sets} == {"Nodes", "Arcs"}


def test_an_argument_must_fit_the_declared_shape() -> None:
    m = Model()
    nodes, others = m.set("Nodes"), m.set("Others")
    wrong = m.subset(m.productset(tail=others, head=others), "Wrong")
    with pytest.raises(TypeMismatchError, match="subset of its declared parent"):
        m.add(NetworkFlow(nodes=nodes, arcs=wrong), name="f")
    with pytest.raises(TypeMismatchError, match="no input or port"):
        m.add(NetworkFlow(nodes=nodes, colour="red"), name="g")


def test_two_instances_are_namespaced_apart() -> None:
    m = Model()
    first, second = m.add(Abs(), name="u"), m.add(Abs(), name="v")
    m.add(first.x == 3)
    m.add(second.x == -2)
    m.minimize(first.value + second.value)
    assert m.bind({}).flat.solve().objective == pytest.approx(5.0)
    with pytest.raises(NameCollisionError):
        m.add(Abs(), name="u")


def test_a_scalar_port_given_an_expression_reads_it() -> None:
    m = Model()
    a, b = m.var("a", lb=-5.0), m.var("b", lb=-5.0)
    m.add(a == 4)
    m.add(b == 1)
    gap = m.add(Abs(x=b - a), name="gap")
    m.minimize(gap.value)
    flat = m.bind({}).flat
    assert flat.solve().objective == pytest.approx(3.0)
    # Substituted, not coupled: no column for the port, no row tying it to b - a.
    assert [c.name for c in flat.columns] == ["a", "b", "gap.value"]
    assert gap.x.node_id == (b - a).node_id


def test_an_indexed_port_given_a_variable_reads_it() -> None:
    def build(given: bool) -> Model:
        m = Model("freight")
        nodes = m.set("Nodes")
        arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
        cap = m.param("cap", index=arcs)
        ship = m.var("ship", index=arcs)
        a = arcs.element()
        m.add(m.forall(a, ship[a] <= cap[a], name="capacity"))
        if given:
            nf = m.add(NetworkFlow(nodes=nodes, arcs=arcs, flow=ship), name="freight")
            assert nf.flow.node_id == ship.node_id
        else:
            nf = m.add(NetworkFlow(nodes=nodes, arcs=arcs), name="freight")
            b = arcs.element()
            m.add(m.forall(b, ship[b] == nf.flow[b], name="tie"))
        m.minimize(nf.total)  # omitted: the instance's own, read off the handle
        return m

    given, tied = build(True).bind(_freight_data()).flat, build(False).bind(_freight_data()).flat
    assert (given.num_cols, given.num_rows) == (tied.num_cols - 3, tied.num_rows - 3)
    assert not any(c.var == "freight.flow" for c in given.columns)
    assert given.solve().objective == pytest.approx(5.0)
    assert tied.solve().objective == pytest.approx(5.0)


def test_a_given_port_keeps_its_bounds_as_rows_only_where_needed() -> None:
    m = Model()
    free, box = m.var("free", lb=-3.0, ub=3.0), m.var("box", ub=2.0)
    # Abs.x is free, so no argument reaches past its bounds and no row is added.
    m.add(Abs(x=free), name="loose")
    bounded = m.add(Abs(x=box), name="bounded")
    m.minimize(bounded.value + m.add(Abs(x=free - box)).value)
    names = [r.name for r in m.bind({}).flat.rows]
    assert not any(n.endswith((".lb", ".ub")) for n in names)

    class Share(Structure):
        part = Port.scalar(ub=1.0)
        whole = Port.cost()

        @formulation(default=True)
        def only(self, f: Formulation) -> None:
            f.charge(self.whole, self.part)

    s = m.add(Share(part=free), name="share")
    m.minimize(s.whole)
    rows = {r.name: (r.lo, r.hi) for r in m.bind({}).flat.rows}
    # free ∈ [-3, 3] reaches past the port's [0, 1]: both bounds become rows.
    assert rows["share.part.lb"][0] == 0.0 and rows["share.part.ub"][1] == 1.0


def test_a_port_takes_only_what_it_can_read_as() -> None:
    m = Model()
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    other = m.subset(m.productset(tail=nodes, head=nodes), "Other")
    wrong_set = m.var("wrong", index=other)
    with pytest.raises(TypeMismatchError, match="indexed over exactly"):
        m.add(NetworkFlow(nodes=nodes, arcs=arcs, flow=wrong_set))
    with pytest.raises(TypeMismatchError, match="indexed: it takes a variable"):
        m.add(NetworkFlow(nodes=nodes, arcs=arcs, flow=m.var("one")))
    with pytest.raises(TypeMismatchError, match="cost port"):
        m.add(NetworkFlow(nodes=nodes, arcs=arcs, total=m.var("t")))
    with pytest.raises(TypeMismatchError, match="integer variable"):
        m.add(IndexedImplication(on=m.var("c", ub=1.0)))


def test_a_given_port_round_trips_the_artifact() -> None:
    m = Model()
    a = m.var("a", lb=-2.0, ub=2.0)
    m.add(a == -1, name="pin")
    gap = m.add(Abs(x=a - 1))
    m.minimize(gap.value)
    again = Model.from_bytes(m.to_bytes())
    assert again.to_bytes() == m.to_bytes()
    attach = next(
        n for n in m.graph.reachable(m.roots) if m.graph.node(n).kind is NodeKind.STRUCT_ATTACH
    )
    assert m.graph.node(attach).attr("ports") == ("x",)
    assert again.bind({}).flat.solve().objective == pytest.approx(2.0)


def test_an_implication_is_written_over_expressions() -> None:
    m = Model()
    x, y = m.var("x", ub=4.0), m.var("y", ub=3.0)
    b = m.var("b", ub=1.0, vtype="bin")
    imp = m.add(Implication(lhs=b, rhs=x + 2 * y <= 5, bound=5))
    m.maximize(x + y + 4 * b)
    flat = m.bind({}).flat
    # lhs, the row and the bound are all given: the model's own columns only, no data.
    assert sorted(c.name for c in flat.columns) == ["b", "x", "y"]
    assert imp.on.node_id == b.node_id
    assert m.demand().params == ()
    assert solve(m.problem({})).objective == pytest.approx(8.5)


def test_an_implication_takes_either_direction() -> None:
    m = Model()
    x, y = m.var("x", ub=4.0), m.var("y", ub=3.0)
    b = m.var("b", ub=1.0, vtype="bin")
    m.add(b == 1)
    m.add(Implication(lhs=b, rhs=x + y >= 3, bound=3))
    m.minimize(x + y)
    assert solve(m.problem({})).objective == pytest.approx(3.0)
    with pytest.raises(TypeMismatchError, match="two implications"):
        Implication(lhs=b, rhs=x == 1)


def test_an_implication_without_a_bound_needs_a_solver_that_enforces_indicators() -> None:
    def build(**given: float) -> Model:
        m = Model()
        b, z = m.var("b", ub=1.0, vtype="bin"), m.var("z", ub=30.0)
        m.add(Implication(lhs=b, rhs=z <= 5, **given))
        m.maximize(z + 3 * b)
        return m

    # The bound is an optional input: absent, big-M is not eligible, and the native formulation is
    # only for a solver that enforces indicators. For a consumer that enforces none it is a gap
    # the report names, not an exception, and one bind refuses.
    absent = build()
    [bound] = absent.demand().params
    assert (bound.name, bound.optional) == ("implication1.bound", True)
    report = absent.check_data({})
    assert not report.ok
    assert report.unrealizable == (
        (
            "implication1",
            (("big_m", ("implication1.bound",)), ("native", ("indicator constraints",))),
        ),
    )
    with pytest.raises(DataGapError, match="no formulation of implication1 is eligible"):
        absent.bind({})
    # The exact solver enforces indicators: the native formulation realizes it (b = 0, z = 30).
    native = solve(absent.problem({}))
    assert (native.objective, native.realization) == (30.0, {"implication1": "native"})
    # With the bound present in the data, or given in the call, big-M is the default.
    assert solve(absent.problem({"implication1.bound": 25})).realization == {
        "implication1": "big_m"
    }
    assert solve(build(bound=25).problem({})).objective == pytest.approx(30.0)


def test_every_library_structure_exposes_what_its_call_omits() -> None:
    # The rule holds for every structure: a port nobody maps is the instance's own variable, an
    # input nobody maps its own data leaf. A bare call maps nothing.
    structures = [getattr(library, name) for name in library.__all__]
    structures = [s for s in structures if isinstance(s, type) and issubclass(s, Structure)]
    assert len(structures) >= 10
    for structure in structures:
        m = Model()
        handle = m.add(structure())
        template = structure.__template__
        instance = f"{structure.__name__.lower()}1"
        for port in template.ports:
            assert getattr(handle, port).graph is m.graph, (structure.__name__, port)
        demanded = {p.name for p in m.demand().params} | {s.name for s in m.demand().sets}
        for name, spec in template.input_specs.items():
            if getattr(spec, "default", None) is None:
                assert f"{instance}.{name}" in demanded, (structure.__name__, name)


def test_an_implication_maps_each_argument_on_its_own() -> None:
    m = Model()
    x = m.var("x", ub=4.0)
    # rhs without lhs: the row reads x - 3, and `on` stays the instance's own binary.
    exposed_on = m.add(Implication(rhs=x <= 3))
    # lhs without rhs: `on` reads b, and the row stays the instance's own variable.
    b = m.var("b", ub=1.0, vtype="bin")
    exposed_row = m.add(Implication(lhs=b), name="own_row")
    m.add(exposed_row.row >= -1)
    m.maximize(x + exposed_on.on)
    data = {"implication1.bound": 5, "own_row.bound": 5}
    columns = {c.name for c in m.bind(data).flat.columns}
    assert "implication1.on" in columns and "implication1.row" not in columns
    assert "own_row.row" in columns and "own_row.on" not in columns
    assert exposed_on.on.graph is m.graph and exposed_row.on.node_id == b.node_id


def test_a_scalar_input_takes_a_number() -> None:
    m = Model()
    imp = m.add(IndexedImplication(rhs=1, bound=10), name="imp")
    m.add(imp.on == 1)
    data = {
        "imp.items": ["p", "q"],
        "imp.coef": {"p": 1, "q": 1},
        "imp.low": {"p": 0, "q": 0},
        "imp.high": {"p": 5, "q": 5},
    }
    p, q = imp.v[m.set("imp.items")["p"]], imp.v[m.set("imp.items")["q"]]
    m.maximize(p + q)
    assert m.bind(data).flat.solve().objective == pytest.approx(1.0)


# ---------------------------------------------------------------------- selection ----------


def _implication() -> Model:
    m = Model()
    imp = m.add(IndexedImplication(), name="imp")
    m.add(imp.on == 1)
    return m


def _implication_data(*, bound: bool) -> dict[str, object]:
    data: dict[str, object] = {
        "imp.items": ["p"],
        "imp.coef": {"p": 2},
        "imp.rhs": 3,
        "imp.low": {"p": -1},
        "imp.high": {"p": 4},
    }
    if bound:
        data["imp.bound"] = 5
    return data


def test_demand_is_conditional_on_the_realization() -> None:
    m = _implication()
    params = {p.name: (p.realizations, p.optional) for p in m.demand().params}
    assert params["imp.bound"] == (("imp:big_m",), True)
    assert params["imp.coef"] == (("imp:big_m", "imp:hull"), False)
    # The bound is optional: absent, big-M is not eligible and the hull is picked instead.
    inst = m.bind(_implication_data(bound=False))
    assert [(p.formulation, p.reason) for p in inst.picks] == [("hull", "available")]
    # Picking big-M by name makes its bound required.
    report = m.check_data(_implication_data(bound=False), select={"imp": "big_m"})
    assert report.missing("imp.bound") == ((),)


def test_strict_mode_does_not_demand_an_absent_optional_input() -> None:
    m = _implication()
    report = m.check_data(_implication_data(bound=False), mode="strict", select={"imp": "hull"})
    assert report.ok, report.summary()


def test_the_picks_are_said_plainly_and_unpicked_internals_vanish() -> None:
    m = _implication()
    hull = m.bind(_implication_data(bound=True), select={"imp": "hull"})
    assert [(p.instance, p.formulation, p.reason) for p in hull.picks] == [
        ("imp", "hull", "selected")
    ]
    assert any(c.var == "imp.hull.off" for c in hull.flat.columns)
    big_m = m.bind(_implication_data(bound=True))
    assert [(p.instance, p.formulation, p.reason) for p in big_m.picks] == [
        ("imp", "big_m", "default")
    ]
    assert not any(c.var.startswith("imp.hull.") for c in big_m.flat.columns)


def test_a_selection_must_name_what_exists() -> None:
    m = _implication()
    with pytest.raises(TypeMismatchError, match="no formulation 'lp'"):
        m.bind(_implication_data(bound=True), select={"imp": "lp"})
    with pytest.raises(TypeMismatchError, match="no attached instance nope"):
        m.bind(_implication_data(bound=True), select={"nope": "hull"})


# ---------------------------------------------------------------------- cost ports ---------


def test_an_objective_pushing_a_cost_port_up_is_refused_where_it_is_written() -> None:
    m = Model()
    gap = m.add(Abs(), name="gap")
    with pytest.raises(CostPortSignError, match=r"pushes cost port 'gap\.value' up"):
        m.maximize(gap.value)
    with pytest.raises(CostPortSignError):
        m.minimize(3 - 2 * gap.value)


def test_a_data_dependent_coefficient_is_judged_at_bind() -> None:
    m = Model()
    gap = m.add(Abs(), name="gap")
    weight = m.param("w")
    m.minimize(weight * gap.value)  # the DAG cannot know the sign of w
    m.add(gap.x == 1)
    assert m.bind({"w": 2}).flat.objective == ((0, 2.0),)
    with pytest.raises(CostPortSignError):
        m.bind({"w": -2})


# ---------------------------------------------------------------------- nesting ------------


def test_a_structure_nests_inside_another() -> None:
    m = Model()
    d = m.add(Distance(), name="d")
    m.add(d.a == 2)
    m.add(d.b == 7)
    m.minimize(d.value)
    inst = m.bind({})
    assert [(p.instance, p.formulation) for p in inst.picks] == [
        ("d", "via_abs"),
        ("d.via_abs.abs", "epigraph"),
    ]
    # The inner port reads as a - b: substituted, so it has no column of its own.
    assert not any(c.name == "d.via_abs.abs.x" for c in inst.flat.columns)
    assert inst.flat.solve().objective == pytest.approx(5.0)
    split = m.bind({}, select={"d.via_abs.abs": "split"})
    assert split.flat.solve().objective == pytest.approx(5.0)


# ---------------------------------------------------------------------- the artifact -------


def test_a_model_with_structures_round_trips_and_binds_identically() -> None:
    m, _ = _freight()
    again = Model.from_bytes(m.to_bytes())
    assert again.to_bytes() == m.to_bytes()
    assert again.bind(_freight_data()).flat == m.bind(_freight_data()).flat


def test_alpha_equivalent_attachments_share_a_fingerprint() -> None:
    first, _ = _freight()
    second, _ = _freight()
    assert first.fingerprint() == second.fingerprint()
