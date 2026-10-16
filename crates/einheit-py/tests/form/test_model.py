"""The builder facade end to end, and the type checks it performs while building."""

from __future__ import annotations

import pytest

from einheit.form import FORMAT_VERSION, BinderHygieneError, Model, NodeKind, TypeMismatchError
from einheit.form.structure import Formulation, Input, Port, Structure, formulation
from fixtures import network_flow


def test_the_model_builds_and_is_hygienic() -> None:
    model = network_flow()
    model.check()
    assert len(model.roots) == 3  # two families + the objective
    assert model.fingerprint()


def test_the_dag_is_instance_size_independent() -> None:
    # A whole min-cost-flow model in a few dozen nodes, with no instance data anywhere: the
    # defining property (R1). The bound is generous — it is asserting the order of magnitude, not
    # a golden count.
    model = network_flow()
    assert len(model.graph.reachable(model.roots)) < 40


def test_declaring_the_same_set_twice_yields_one_node() -> None:
    m = Model()
    assert m.set("Nodes").node_id == m.set("Nodes").node_id


def test_axes_come_from_the_product_through_the_subset() -> None:
    m = Model()
    nodes = m.set("Nodes")
    pairs = m.productset(tail=nodes, head=nodes)
    arcs = m.subset(pairs, "Arcs")
    assert arcs.axes == ("tail", "head")


def test_projection_is_typed_by_the_product_axis() -> None:
    m = Model()
    nodes = m.set("Nodes")
    pairs = m.productset(tail=nodes, head=nodes)
    arcs = m.subset(pairs, "Arcs")
    arc = arcs.element()
    assert arc.head.set_id == nodes.node_id


def test_an_unknown_axis_is_an_attribute_error() -> None:
    m = Model()
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    with pytest.raises(AttributeError, match="not an axis"):
        _ = arcs.element().middle


def test_indexing_with_a_foreign_element_is_rejected() -> None:
    m = Model()
    nodes = m.set("Nodes")
    others = m.set("Others")
    x = m.var("x", index=nodes)
    with pytest.raises(TypeMismatchError, match="does not range over"):
        _ = x[others.element()]


def test_indexing_with_an_element_of_a_subset_is_accepted() -> None:
    # A restriction of the index set still indexes it — that is what `traces_to` is for.
    m = Model()
    nodes = m.set("Nodes")
    core = m.subset(nodes, "Core")
    x = m.var("x", index=nodes)
    assert x[core.element()].kind is NodeKind.VAR_ACCESS


def test_a_filter_binder_must_range_over_the_set_being_filtered() -> None:
    m = Model()
    nodes = m.set("Nodes")
    others = m.set("Others")
    pairs = m.productset(tail=others, head=others)
    arcs = m.subset(pairs, "Arcs")
    foreign = arcs.element()
    with pytest.raises(TypeMismatchError, match="does not range over"):
        _ = nodes.where(foreign, foreign.head == others.element())


def test_a_bound_symbol_cannot_be_reused_as_a_binder() -> None:
    m = Model()
    nodes = m.set("Nodes")
    x = m.var("x", index=nodes)
    n = nodes.element()
    literal = nodes["hub"]
    with pytest.raises(TypeMismatchError, match=r"set\.element\(\)"):
        _ = m.sum(literal, x[n])


def test_a_literal_element_reference_carries_its_obligation() -> None:
    m = Model()
    nodes = m.set("Nodes")
    hub = nodes["hub"]
    node = m.graph.node(hub.node_id)
    assert node.kind is NodeKind.ELEMENT_REF
    assert m.graph.node(node.children[0]).kind is NodeKind.SET_DECL
    assert m.graph.node(node.children[1]).attr("key") == "hub"


def test_a_defaulted_parameter_records_its_default_as_a_node() -> None:
    # Not a Python value on the side: the default is a DAG expression, so it survives
    # serialization and M2 can tell "sparse but defaulted" from "missing" (§6.3).
    m = Model()
    nodes = m.set("Nodes")
    cap = m.param("cap", index=nodes, default=3.0)
    decl = m.graph.node(cap.node_id)
    assert len(decl.children) == 2
    assert m.graph.node(decl.children[1]).attr("value") == 3.0


def test_the_objective_carries_its_sense() -> None:
    m = Model()
    nodes = m.set("Nodes")
    x = m.var("x", index=nodes)
    n = nodes.element()
    stmt = m.maximize(m.sum(n, x[n]))
    assert m.graph.node(stmt.node_id).attr("sense") == "max"


def test_canonical_text_round_trips_through_the_fingerprint() -> None:
    model = network_flow()
    assert f'"body": ["einheit_form", {FORMAT_VERSION}, [' in model.canonical_text()
    assert Model.from_json(model.canonical_text()).fingerprint() == model.fingerprint()
    assert model.fingerprint() == network_flow().fingerprint()


# --------------------------------------------------------------- construction-time refusals ---


def test_a_constraint_cannot_state_a_strict_relation() -> None:
    m = Model()
    x = m.var("x")
    with pytest.raises(TypeMismatchError, match="strict relation 'lt'"):
        m.add(x < 1)


def test_a_constraint_family_cannot_state_a_strict_relation() -> None:
    m = Model()
    nodes = m.set("Nodes")
    x = m.var("x", index=nodes)
    n = nodes.element()
    with pytest.raises(TypeMismatchError, match="strict relation 'gt'"):
        m.forall(n, x[n] > 0)


def test_an_element_comparison_is_not_a_constraint() -> None:
    m = Model()
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    a = arcs.element()
    with pytest.raises(TypeMismatchError, match="filter predicate"):
        m.forall(a, a.head == a.tail)


def test_a_filter_predicate_cannot_read_a_decision_variable() -> None:
    m = Model()
    nodes = m.set("Nodes")
    x = m.var("x", index=nodes)
    n = nodes.element()
    with pytest.raises(TypeMismatchError, match="decision variable"):
        nodes.where(n, x[n] >= 1)


def test_a_default_cannot_read_a_decision_variable() -> None:
    m = Model()
    z = m.var("z")
    with pytest.raises(TypeMismatchError, match="decision variable"):
        m.param("p", index=m.set("Nodes"), default=z)


def test_a_declaration_cannot_range_over_an_open_set() -> None:
    # The index set would depend on the enclosing family's binder — a declaration that means a
    # different thing at every use.
    m = Model()
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    n, a = nodes.element(), arcs.element()
    outgoing = arcs.where(a, a.tail == n)
    with pytest.raises(BinderHygieneError, match="binder symbol"):
        m.var("y", index=outgoing)


def test_a_scalar_declaration_is_indexed_by_the_unit_set() -> None:
    m = Model()
    z = m.var("z")
    decl = m.graph.node(m.graph.node(z.node_id).children[0])
    unit = m.graph.node(decl.children[0])
    assert (unit.kind, unit.children, unit.attr("axes")) == (NodeKind.SET_PRODUCT, (), ())
    assert m.productset().node_id == decl.children[0]


def test_a_family_added_with_a_name_carries_it() -> None:
    # add(statement, name=...) names a family built without one — in a model and in a formulation.
    m = Model()
    items = m.set("I")
    x = m.var("x", index=items)
    m.add(m.forall(items, lambda i: x[i] <= 1), name="cap")
    flat = m.bind({"I": ["a", "b"]}).flat
    assert [r.name for r in flat.rows] == ["cap[a]", "cap[b]"]

    class Capped(Structure):
        items = Input.set()
        y = Port.var("items")

        @formulation(default=True)
        def only(self, f: Formulation) -> None:
            f.add(f.forall(self.items, lambda i: self.y[i] <= 2), name="cap")

    mc = Model()
    mc.add(Capped(), name="c")
    names = [r.name for r in mc.bind({"c.items": ["a"]}).flat.rows]
    assert names == ["c.only.cap[a]"]


def test_a_statement_named_twice_differently_is_refused() -> None:
    m = Model()
    items = m.set("I")
    x = m.var("x", index=items)
    with pytest.raises(TypeMismatchError, match="already named 'cap'"):
        m.add(m.forall(items, lambda i: x[i] <= 1, name="cap"), name="limit")
