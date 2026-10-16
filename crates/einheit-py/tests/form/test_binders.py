"""de Bruijn abstraction, alpha-equivalence, and binder hygiene."""

from __future__ import annotations

import pytest

from einheit.form import BinderHygieneError, Graph, Model, NodeKind, free_symbols
from einheit.form.graph import check_binder_hygiene
from fixtures import network_flow


def test_alpha_equivalent_models_share_a_fingerprint() -> None:
    # The two builds differ only in the order the binder symbols were allocated, i.e. in names the
    # canonical form does not have. This is the property M3 turns into byte-identical files.
    assert network_flow().fingerprint() == network_flow(binders_first=True).fingerprint()


def test_the_model_name_is_not_part_of_the_fingerprint() -> None:
    assert network_flow(name="a").fingerprint() == network_flow(name="b").fingerprint()


def test_no_free_symbol_survives_into_the_roots() -> None:
    model = network_flow()
    assert free_symbols(model.graph, model.roots) == set()


def test_a_binder_occurrence_carries_only_its_index() -> None:
    model = network_flow()
    occurrences = [
        model.graph.node(node_id)
        for node_id in model.graph.reachable(model.roots)
        if model.graph.node(node_id).kind is NodeKind.INDEX_SYM
    ]
    assert occurrences
    for node in occurrences:
        assert node.children == ()
        assert [name for name, _ in node.attrs] == ["debruijn"]


def test_nested_binders_get_distinct_indices() -> None:
    # `node` is free across the filter body inside the sum inside the family, so it must come out
    # one level further than the filter's own binder.
    model = network_flow()
    indices = {
        model.graph.node(node_id).int_attr("debruijn")
        for node_id in model.graph.reachable(model.roots)
        if model.graph.node(node_id).kind is NodeKind.INDEX_SYM
    }
    assert indices == {0, 1}


def test_the_parametric_filter_is_one_node() -> None:
    # `A.where(a.head == n)` must not be |N| nodes: the family's binder is a *parameter* of the
    # filter, which is what keeps the DAG instance-size independent (R1).
    model = network_flow()
    filters = [
        node_id
        for node_id in model.graph.reachable(model.roots)
        if model.graph.node(node_id).kind is NodeKind.SET_FILTER
    ]
    assert len(filters) == 2  # one for inflow, one for outflow


def test_an_escaping_binder_is_rejected_at_construction() -> None:
    model = Model()
    nodes = model.set("Nodes")
    x = model.var("x", index=nodes)
    loose = nodes.element()
    with pytest.raises(BinderHygieneError, match="escaped its scope"):
        _ = model.add(x[loose] <= 1)


def test_a_dangling_index_is_rejected() -> None:
    g = Graph()
    stmt = g.intern(NodeKind.CONSTRAINT, (g.bound_sym(0),))
    with pytest.raises(BinderHygieneError, match="dangling"):
        check_binder_hygiene(g, (stmt,))


def test_shared_subexpressions_are_physically_shared() -> None:
    # Both flow legs sum the same `x[a]` body under the same binder, so the abstracted body is one
    # node — the property that makes M2's demand analysis linear in DAG size.
    model = network_flow()
    sums = [
        model.graph.node(node_id)
        for node_id in model.graph.reachable(model.roots)
        if model.graph.node(node_id).kind is NodeKind.SUM
    ]
    flow_sums = [
        node for node in sums if model.graph.node(node.children[0]).kind is NodeKind.SET_FILTER
    ]
    assert len(flow_sums) == 2
    inflow, outflow = flow_sums
    assert inflow.children[1] == outflow.children[1]  # same body, one node
    assert inflow.children[0] != outflow.children[0]  # different domains
