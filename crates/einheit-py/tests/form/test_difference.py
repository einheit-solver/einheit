"""Set difference and membership: ``A - B`` and ``e.within(B)``.

Both compose from existing kinds — a count of equal members — so they are construction sugar, no
format change; bind hashes ``B`` once when it is closed instead of scanning it per element (pinned
by the core's own test, ``eval::tests``).
"""

from __future__ import annotations

import pytest

from einheit.form import Model, TypeMismatchError, card


def _routing(use_operator: bool) -> Model:
    m = Model("routing")
    nodes = m.set("Nodes")
    arcs = m.subset(m.productset(tail=nodes, head=nodes), "Arcs")
    forbidden = m.subset(arcs, "Forbidden")
    length = m.param("length", index=arcs)
    x = m.var("x", index=arcs, ub=1.0)
    if use_operator:
        allowed = arcs - forbidden
    else:
        a, b = arcs.element(), forbidden.element()
        allowed = arcs.where(a, card(forbidden.where(b, b == a)) == 0)
    m.minimize(m.sum(allowed, lambda c: length[c] * x[c]))
    m.add(m.forall(allowed, lambda c: x[c] >= 1, name="use"))
    return m


DATA: dict[str, object] = {
    "Nodes": ["u", "v", "w"],
    "Arcs": [("u", "v"), ("u", "w"), ("v", "w")],
    "Forbidden": [("u", "w")],
    "length": {("u", "v"): 1, ("u", "w"): 5, ("v", "w"): 2},
}


def test_difference_is_the_count_composition() -> None:
    assert _routing(True).fingerprint() == _routing(False).fingerprint()


def test_difference_keeps_what_the_subtrahend_lacks() -> None:
    flat = _routing(True).bind(DATA).flat
    assert [r.name for r in flat.rows] == ["use[u,v]", "use[v,w]"]


def test_membership_is_a_relation_for_filters() -> None:
    m = Model()
    items = m.set("Items")
    chosen = m.subset(items, "Chosen")
    x = m.var("x", index=items)
    m.add(m.forall(items.where(lambda i: i.within(chosen)), lambda i: x[i] <= 1, name="cap"))
    rows = m.bind({"Items": ["a", "b", "c"], "Chosen": ["a", "c"]}).flat.rows
    assert [r.name for r in rows] == ["cap[a]", "cap[c]"]


def test_difference_needs_one_kind_of_element() -> None:
    m = Model()
    a, b = m.set("A"), m.set("B")
    with pytest.raises(TypeMismatchError, match="same kind of element"):
        _ = a - b
    with pytest.raises(TypeMismatchError, match="same kind of element"):
        a.element().within(b)


def test_a_subtrahend_member_outside_the_set_is_a_gap() -> None:
    report = _routing(True).check_data({**DATA, "Forbidden": [("w", "u")]})
    assert not report.ok
    assert [v.element for v in report.membership_errors] == [("w", "u")]
