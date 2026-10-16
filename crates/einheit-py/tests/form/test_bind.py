"""Bind end to end: the gap report on a fixture set, the two modes, and the flat model it builds.

The acceptance bar for M2 is that the report is **machine-readable and complete**: every
kind of gap the design names is produced by some fixture here and asserted by its exact entries,
not by a message. "Complete" also means *all at once* — the multi-gap fixture checks that one bind
names every gap in the data rather than stopping at the first.
"""

from __future__ import annotations

import json
import math

import pytest

from einheit.form import (
    DataGapError,
    DataGapReport,
    Model,
    NameCollisionError,
    NonlinearError,
)
from fixtures import network_flow, network_flow_data

# ---------------------------------------------------------------------- the happy path -------


def test_the_flow_model_binds_and_expands() -> None:
    inst = network_flow().bind(network_flow_data())
    flat = inst.flat
    assert [c.name for c in flat.columns] == ["x[a,b]", "x[b,c]", "x[a,c]"]
    rows = {row.name: row for row in flat.rows}
    # conserve[a]: inflow - outflow = -x[a,b] - x[a,c] = -2
    assert rows["conserve[a]"].coeffs == ((0, -1.0), (2, -1.0))
    assert (rows["conserve[a]"].lo, rows["conserve[a]"].hi) == (-2.0, -2.0)
    assert rows["conserve[b]"].coeffs == ((0, 1.0), (1, -1.0))
    # The supplied capacity is a real row bound; the defaulted +inf ones are free rows.
    assert rows["capacity[a,b]"].hi == 1.0
    assert rows["capacity[a,c]"].hi == math.inf
    assert flat.sense == "min"
    assert flat.objective == ((0, 1.0), (1, 1.0), (2, 3.0))
    assert inst.defaulted == (("cap", 2),)
    assert inst.report.ok


def test_a_known_optimum_is_feasible_and_scores_its_cost() -> None:
    # One unit over the capacitated two-hop path, one over the direct arc: 1 + 1 + 3 = 5.
    flat = network_flow().bind(network_flow_data()).flat
    x = [1.0, 1.0, 1.0]
    assert flat.max_violation(x) == 0.0
    assert flat.objective_value(x) == 5.0
    assert flat.max_violation([2.0, 2.0, 0.0]) == 1.0  # breaks capacity[a,b] by one unit


def test_rows_follow_the_domain_order_of_the_data() -> None:
    data = network_flow_data()
    data["Nodes"] = ["c", "b", "a"]
    flat = network_flow().bind(data).flat
    conserve = [row.name for row in flat.rows if row.name.startswith("conserve")]
    assert conserve == ["conserve[c]", "conserve[b]", "conserve[a]"]


def test_members_may_arrive_as_axis_keyed_rows() -> None:
    # A DataFrame row, say: keyed by axis name, in any column order.
    data = network_flow_data()
    data["Arcs"] = [{"head": "b", "tail": "a"}, {"tail": "b", "head": "c"}, ["a", "c"]]
    assert network_flow().bind(data).flat.num_cols == 3


# ---------------------------------------------------------------------- the gaps -------------


def test_a_missing_set_is_reported_with_every_parameter_it_hides() -> None:
    data = network_flow_data()
    del data["Arcs"]
    del data["cost"]
    report = network_flow().check_data(data)
    assert report.missing_sets == ("Arcs",)
    # `cost` is supplied nowhere and its index set is unknown: listed, keys unknowable yet.
    assert dict(report.missing_params)["cost"] == ()
    # `cap` has a default, so it is never missing.
    assert "cap" not in dict(report.missing_params)


def test_missing_parameter_entries_are_listed_exactly() -> None:
    data = network_flow_data()
    data["cost"] = {("a", "b"): 1.0}
    report = network_flow().check_data(data)
    assert report.missing("cost") == (("b", "c"), ("a", "c"))
    assert not report.missing_sets


def test_a_subset_member_outside_its_parent_is_a_membership_violation() -> None:
    data = network_flow_data()
    data["Arcs"] = [("a", "b"), ("b", "c"), ("a", "c"), ("a", "z")]
    report = network_flow().check_data(data)
    [violation] = [v for v in report.membership_errors if v.kind == "subset"]
    assert violation.element == ("a", "z")
    assert violation.source == "Arcs"
    assert violation.set == "product(tail=Nodes, head=Nodes)"


def test_a_parameter_entry_keyed_outside_its_index_set_is_a_violation() -> None:
    data = network_flow_data()
    data["cost"] = {("a", "b"): 1.0, ("b", "c"): 1.0, ("a", "c"): 3.0, ("c", "a"): 9.0}
    report = network_flow().check_data(data)
    [violation] = report.membership_errors
    assert (violation.kind, violation.element, violation.source) == (
        "param_key",
        ("c", "a"),
        "cost",
    )


def test_a_literal_element_outside_its_set_is_a_violation() -> None:
    m = Model()
    nodes = m.set("Nodes")
    x = m.var("x", index=nodes)
    m.add(x[nodes["hub"]] >= 1)
    report = m.check_data({"Nodes": ["a", "b"]})
    [violation] = report.membership_errors
    assert (violation.kind, violation.element, violation.set) == ("element_ref", "hub", "Nodes")
    assert m.bind({"Nodes": ["a", "hub"]}).flat.num_rows == 1


def test_an_index_outside_its_declared_domain_is_a_violation() -> None:
    # x lives on Arcs only; indexing it by a pair of nodes type-checks axis by axis, and the
    # pair's membership in Arcs is then an obligation bind has to check.
    m = Model()
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    x = m.var("x", index=arcs)
    i, j = nodes.element(), nodes.element()
    m.add(m.forall(i, m.sum(j, x[i, j]) <= 1, name="out"))
    report = m.check_data({"Nodes": ["a", "b"], "Arcs": [("a", "b")]})
    kinds = {(v.kind, v.element) for v in report.membership_errors}
    assert ("index_domain", ("a", "a")) in kinds
    assert ("index_domain", ("b", "a")) in kinds
    assert all(v.source == "x" for v in report.membership_errors)


def test_dtype_violations_cover_elements_values_and_tables() -> None:
    m = Model()
    items = m.set("Items")
    weight = m.param("w", index=items)
    count = m.param("k", index=items, dtype="int")
    x = m.var("x", index=items)
    i = items.element()
    m.add(m.forall(i, weight[i] * x[i] <= count[i]))
    report = m.check_data(
        {
            "Items": ["a", "b", 2.5],  # a float key is not an element
            "w": {"a": "heavy", "b": math.nan},
            "k": {"a": 1.5, "b": True},
        }
    )
    got = {(v.leaf, v.value, v.expected) for v in report.dtype_errors}
    assert ("Items", "2.5", "a str or int element") in got
    assert ("w", "'heavy'", "a real value") in got
    assert ("w", "nan", "a real value") in got
    assert ("k", "1.5", "a int value") in got
    assert ("k", "True", "a int value") in got
    report = m.check_data({"Items": "ab", "w": [1, 2], "k": {}})
    tables = {(v.leaf, v.expected) for v in report.dtype_errors}
    assert tables == {("Items", "an iterable of elements"), ("w", "a mapping from index to value")}


def test_one_bind_reports_every_gap_at_once() -> None:
    data = network_flow_data()
    data["Arcs"] = [("a", "b"), ("b", "c"), ("a", "c"), ("a", "z")]
    data["cost"] = {("a", "b"): 1.0, ("b", "c"): "one"}
    del data["balance"]
    report = network_flow().check_data(data)
    assert report.missing("cost") == (("a", "c"), ("a", "z"))
    assert report.missing("balance") == ("a", "b", "c")
    assert {v.kind for v in report.membership_errors} == {"subset"}
    assert [v.leaf for v in report.dtype_errors] == ["cost"]
    assert not report.ok


def test_unused_data_is_reported_but_never_fails_the_bind() -> None:
    data = network_flow_data()
    data["capacity"] = {}  # a typo for `cap`
    inst = network_flow().bind(data)
    assert inst.report.unused == ("capacity",)


# ---------------------------------------------------------------------- the two modes --------


def _priced_core() -> Model:
    """Only the `Core` subset of the nodes is priced — so `price` is touched on Core alone."""
    m = Model()
    nodes = m.set("Nodes")
    core = m.subset(nodes, "Core")
    price = m.param("price", index=nodes)
    x = m.var("x", index=nodes, ub=1.0)
    n = core.element()
    m.maximize(m.sum(n, price[n] * x[n]))
    return m


def test_strict_and_demand_driven_modes_are_distinct() -> None:
    data = {"Nodes": ["a", "b", "c"], "Core": ["a"], "price": {"a": 5.0}}
    m = _priced_core()
    assert m.check_data(data, mode="demand").ok
    strict = m.check_data(data, mode="strict")
    assert strict.missing("price") == ("b", "c")
    assert strict.mode == "strict"
    with pytest.raises(DataGapError) as caught:
        m.bind(data, mode="strict")
    assert caught.value.report == strict


def test_a_default_covers_strict_mode_too() -> None:
    m = Model()
    nodes = m.set("Nodes")
    price = m.param("price", index=nodes, default=1.0)
    x = m.var("x", index=nodes)
    n = nodes.element()
    m.minimize(m.sum(n, price[n] * x[n]))
    inst = m.bind({"Nodes": ["a", "b"], "price": {"a": 3.0}}, mode="strict")
    assert inst.flat.objective == ((0, 3.0), (1, 1.0))
    assert inst.defaulted == (("price", 1),)


# ---------------------------------------------------------------------- the agent loop -------


def test_the_agent_loop_converges_from_nothing() -> None:
    # model → report → fetch exactly what it names → bind again, until it binds.
    source = network_flow_data()
    data: dict[str, object] = {}
    for _ in range(4):
        report = network_flow().check_data(data)
        if report.ok:
            break
        for name in (*report.missing_sets, *(name for name, _ in report.missing_params)):
            data[name] = source[name]
    assert network_flow().bind(data).flat.num_cols == 3
    assert "cap" not in data  # defaulted, so never asked for


def test_the_report_is_plain_json() -> None:
    data = network_flow_data()
    data["Arcs"] = [("a", "b"), ("a", "z")]
    data["cost"] = {("a", "b"): True}
    report = network_flow().check_data(data)
    decoded = json.loads(report.to_json())
    assert decoded["ok"] is False
    assert decoded["membership_errors"][0]["element"] == ["a", "z"]
    assert decoded["dtype_errors"][0] == {
        "leaf": "cost",
        "key": ["a", "b"],
        "value": "True",
        "expected": "a real value",
    }
    assert set(decoded) == {
        "ok",
        "mode",
        "missing_sets",
        "missing_params",
        "membership_errors",
        "dtype_errors",
        "unrealizable",
        "unused",
    }
    assert decoded["unrealizable"] == {}


def test_the_error_carries_the_report_and_a_summary() -> None:
    data = network_flow_data()
    del data["Nodes"]
    with pytest.raises(DataGapError, match="missing sets: Nodes") as caught:
        network_flow().bind(data)
    assert isinstance(caught.value.report, DataGapReport)


# ---------------------------------------------------------------------- scalars ---------------


def _knapsack() -> Model:
    m = Model("knapsack")
    items = m.set("Items")
    value = m.param("v", index=items)
    weight = m.param("w", index=items)
    capacity = m.param("C")
    pick = m.var("x", index=items, vtype="bin")
    i = items.element()
    m.add(m.sum(i, weight[i] * pick[i]) <= capacity, name="capacity")
    m.maximize(m.sum(i, value[i] * pick[i]))
    return m


def test_a_scalar_parameter_binds_from_a_bare_number() -> None:
    data = {"Items": ["a", "b"], "v": {"a": 3, "b": 4}, "w": {"a": 2, "b": 3}, "C": 4}
    flat = _knapsack().bind(data).flat
    [row] = flat.rows
    assert (row.name, row.coeffs, row.hi) == ("capacity", ((0, 2.0), (1, 3.0)), 4.0)
    assert [(c.lb, c.ub, c.vtype) for c in flat.columns] == [(0.0, 1.0, "bin")] * 2
    assert flat.sense == "max"


def test_a_missing_scalar_is_reported_under_the_unit_key() -> None:
    data = {"Items": ["a"], "v": {"a": 1}, "w": {"a": 1}}
    assert _knapsack().check_data(data).missing("C") == ((),)


def test_a_scalar_variable_is_one_column() -> None:
    m = Model()
    z = m.var("z", lb=-1.0, ub=1.0)
    m.minimize(z)
    flat = m.bind({}).flat
    assert [(c.name, c.key) for c in flat.columns] == [("z", ())]
    assert flat.objective == ((0, 1.0),)


# ---------------------------------------------------------------------- expression semantics --


def test_a_filter_over_parameter_values_is_evaluated_against_the_data() -> None:
    m = Model()
    items = m.set("Items")
    size = m.param("s", index=items)
    x = m.var("x", index=items)
    i = items.element()
    small = items.where(i, size[i] <= 2)
    j = small.element()
    m.add(m.forall(j, x[j] >= 1, over=small, name="small"))
    flat = m.bind({"Items": ["a", "b", "c"], "s": {"a": 1, "b": 5, "c": 2}}).flat
    assert [row.name for row in flat.rows] == ["small[a]", "small[c]"]


def test_set_algebra_keeps_a_deterministic_member_order() -> None:
    m = Model()
    left, right = m.set("L"), m.set("R")
    union, inter = m.union(left, right), m.intersect(left, right)
    x = m.var("x", index=union)
    y = m.var("y", index=inter)
    u, v = union.element(), inter.element()
    m.minimize(m.sum(u, x[u]) + m.sum(v, y[v]))
    flat = m.bind({"L": ["b", "a", "c"], "R": ["c", "d", "a"]}).flat
    assert [c.name for c in flat.columns] == ["x[b]", "x[a]", "x[c]", "x[d]", "y[a]", "y[c]"]


def test_a_row_whose_terms_cancel_is_kept() -> None:
    # Σ over an empty set ≥ 1 is infeasible; dropping the row would silently change the answer.
    m = Model()
    items = m.set("Items")
    x = m.var("x", index=items)
    i = items.element()
    m.add(m.sum(i, x[i]) >= 1, name="cover")
    [row] = m.bind({"Items": []}).flat.rows
    assert (row.coeffs, row.lo) == ((), 1.0)


def test_a_product_of_two_variables_is_refused_at_bind() -> None:
    m = Model()
    items = m.set("Items")
    x = m.var("x", index=items)
    i = items.element()
    m.add(m.forall(i, x[i] * x[i] <= 1))
    with pytest.raises(NonlinearError):
        m.bind({"Items": ["a"]})


def test_a_long_chain_binds_without_recursion() -> None:
    # `a + b + c + …` is a left-deep chain; the evaluator walks its spine iteratively.
    m = Model()
    z = m.var("z")
    total = z * 0.0
    for k in range(5000):
        total = total + m.const(float(k))
    m.minimize(total)
    assert m.bind({}).flat.offset == sum(range(5000))


def test_two_declarations_cannot_share_a_name() -> None:
    m = Model()
    m.set("Nodes")
    with pytest.raises(NameCollisionError):
        m.param("Nodes", index=m.set("Other"))
