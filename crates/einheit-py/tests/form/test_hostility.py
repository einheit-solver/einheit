"""R7 — a symbolic object must fail loudly when used as a concrete value (§3.4).

This is not defensive politeness: it is the precondition for the §5.3 tracing sugar. A construct
that would need to evaluate a symbol has to raise at trace time, because the alternative is silently
folding instance-dependent logic into the model at build time.
"""

from __future__ import annotations

import operator

import pytest

from einheit.form import Expr, Model, RelExpr, SymbolicValueError


def _model() -> tuple[Model, Expr]:
    m = Model()
    nodes = m.set("Nodes")
    x = m.var("x", index=nodes)
    n = nodes.element()
    return m, x[n]


def test_an_expression_has_no_truth_value() -> None:
    _, expr = _model()
    with pytest.raises(SymbolicValueError, match="no truth value"):
        _ = bool(expr)


def test_a_set_is_not_iterable() -> None:
    m = Model()
    nodes = m.set("Nodes")
    with pytest.raises(SymbolicValueError, match="not iterable"):
        _ = list(nodes)


def test_membership_is_a_bind_time_obligation_not_a_question() -> None:
    m = Model()
    nodes = m.set("Nodes")
    with pytest.raises(SymbolicValueError, match="obligation"):
        _ = "hub" in nodes


def test_no_length_no_number_no_index() -> None:
    _, expr = _model()
    with pytest.raises(SymbolicValueError):
        _ = len(expr)
    with pytest.raises(SymbolicValueError):
        _ = int(expr)
    with pytest.raises(SymbolicValueError):
        _ = float(expr)
    with pytest.raises(SymbolicValueError):
        _ = operator.index(expr)


def test_comparison_builds_a_relation_not_a_bool() -> None:
    _, expr = _model()
    assert isinstance(expr <= 1, RelExpr)
    assert isinstance(expr == 1, RelExpr)
    assert isinstance(expr != 1, RelExpr)


def test_element_comparison_builds_a_relation() -> None:
    m = Model()
    nodes = m.set("Nodes")
    pairs = m.productset(tail=nodes, head=nodes)
    arcs = m.subset(pairs, "Arcs")
    arc = arcs.element()
    node = nodes.element()
    assert isinstance(arc.head == node, RelExpr)


def test_symbolic_handles_are_unhashable() -> None:
    # Overriding __eq__ to build a Rel makes hashing incoherent, so Python drops __hash__ — which
    # also stops a symbol being used as a dict key, another way of treating it as a value.
    _, expr = _model()
    holder: dict[object, int] = {}
    key: object = expr
    with pytest.raises(TypeError):
        holder[key] = 1
