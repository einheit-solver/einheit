"""Static demand analysis — the data a model needs, read off the DAG with no data at all."""

from __future__ import annotations

import json

from einheit.form import Model
from fixtures import network_flow


def test_the_flow_model_demands_its_sets_params_and_subset_edge() -> None:
    demand = network_flow().demand()
    assert [(s.name, s.kind, s.axes, s.parent) for s in demand.sets] == [
        ("Nodes", "set", (), None),
        ("Arcs", "subset", ("tail", "head"), "product(tail=Nodes, head=Nodes)"),
    ]
    params = {p.name: p for p in demand.params}
    assert set(params) == {"balance", "cap", "cost"}
    assert params["cap"].has_default
    assert not params["cost"].has_default
    assert params["cost"].index == "Arcs"
    assert params["cost"].axes == ("tail", "head")
    assert [(o.kind, o.subset) for o in demand.obligations] == [("subset", "Arcs")]


def test_an_unreached_declaration_demands_nothing() -> None:
    m = Model()
    nodes = m.set("Nodes")
    m.param("unused", index=m.set("Elsewhere"))
    x = m.var("x", index=nodes)
    n = nodes.element()
    m.minimize(m.sum(n, x[n]))
    demand = m.demand()
    assert [s.name for s in demand.sets] == ["Nodes"]
    assert demand.params == ()


def test_coverage_tells_a_whole_domain_from_a_restriction() -> None:
    m = Model()
    nodes = m.set("Nodes")
    core = m.subset(nodes, "Core")
    everywhere = m.param("a", index=nodes)
    on_core = m.param("b", index=nodes)
    at_hub = m.param("c", index=nodes)
    x = m.var("x", index=nodes)
    n, k = nodes.element(), core.element()
    m.add(m.forall(n, x[n] <= everywhere[n]))
    m.add(m.forall(k, x[k] <= on_core[k]))
    m.add(x[nodes["hub"]] <= at_hub[nodes["hub"]])
    coverage = {p.name: p.coverage for p in m.demand().params}
    assert coverage == {"a": "full", "b": "partial", "c": "partial"}


def test_a_literal_reference_is_listed_as_an_obligation() -> None:
    m = Model()
    nodes = m.set("Nodes")
    x = m.var("x", index=nodes)
    m.add(x[nodes["hub"]] >= 1)
    [obligation] = m.demand().obligations
    assert (obligation.kind, obligation.set, obligation.element) == ("element_ref", "Nodes", "hub")


def test_a_scalar_parameter_has_the_unit_index() -> None:
    m = Model()
    cap = m.param("C", dtype="int")
    z = m.var("z")
    m.add(z <= cap)
    [param] = m.demand().params
    assert (param.name, param.index, param.axes, param.dtype) == ("C", "product()", (), "int")
    assert param.coverage == "full"


def test_the_demand_is_plain_json() -> None:
    decoded = json.loads(network_flow().demand().to_json())
    assert set(decoded) == {"sets", "params", "obligations"}
    assert decoded["sets"][1]["axes"] == ["tail", "head"]
