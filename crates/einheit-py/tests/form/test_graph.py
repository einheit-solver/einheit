"""Interning, schema enforcement, and the canonical fingerprint."""

from __future__ import annotations

import pytest

from einheit.form import Graph, NodeKind, SchemaError


def test_structurally_equal_nodes_are_one_node() -> None:
    g = Graph()
    first = g.intern(NodeKind.SET_DECL, (), {"name": "Nodes"})
    second = g.intern(NodeKind.SET_DECL, (), {"name": "Nodes"})
    assert first == second
    assert len(g) == 1


def test_attribute_order_does_not_create_a_second_node() -> None:
    g = Graph()
    index = g.intern(NodeKind.SET_DECL, (), {"name": "A"})
    a = g.intern(NodeKind.VAR_DECL, (index,), {"name": "x", "vtype": "cont", "lb": 0.0, "ub": 1.0})
    b = g.intern(NodeKind.VAR_DECL, (index,), {"ub": 1.0, "lb": 0.0, "vtype": "cont", "name": "x"})
    assert a == b


def test_attribute_values_are_type_tagged() -> None:
    # Python says True == 1 == 1.0 and hashes them alike; the IR must not. Without the tag these
    # three would collapse into one Const node.
    g = Graph()
    ids = {
        g.intern(NodeKind.CONST, (), {"value": True}),
        g.intern(NodeKind.CONST, (), {"value": 1}),
        g.intern(NodeKind.CONST, (), {"value": 1.0}),
    }
    assert len(ids) == 3


def test_arity_is_enforced() -> None:
    g = Graph()
    left = g.intern(NodeKind.CONST, (), {"value": 1.0})
    with pytest.raises(SchemaError, match="children"):
        _ = g.intern(NodeKind.REL, (left,), {"op": "le"})


def test_missing_and_unknown_attributes_are_rejected() -> None:
    g = Graph()
    with pytest.raises(SchemaError, match="missing required"):
        _ = g.intern(NodeKind.SET_DECL, ())
    with pytest.raises(SchemaError, match="unknown attribute"):
        _ = g.intern(NodeKind.SET_DECL, (), {"name": "N", "colour": "red"})


def test_an_occurrence_is_either_open_or_closed_never_both() -> None:
    g = Graph()
    with pytest.raises(SchemaError, match="exactly one"):
        _ = g.intern(NodeKind.INDEX_SYM, (), {"free": 0, "debruijn": 0})
    with pytest.raises(SchemaError, match="exactly one"):
        _ = g.intern(NodeKind.INDEX_SYM, ())


def test_reachable_is_post_order() -> None:
    g = Graph()
    leaf = g.intern(NodeKind.SET_DECL, (), {"name": "N"})
    sub = g.intern(NodeKind.SET_SUBSET, (leaf,), {"name": "S"})
    order = g.reachable((sub,))
    assert order == [leaf, sub]


def test_fingerprint_ignores_nodes_outside_the_roots() -> None:
    # Construction order shifts every later node id, so a fingerprint over raw ids would be
    # unstable. Canonical renumbering is what makes an unrelated declaration invisible.
    g = Graph()
    root = g.intern(NodeKind.SET_DECL, (), {"name": "N"})
    before = g.fingerprint((root,))
    _ = g.intern(NodeKind.SET_DECL, (), {"name": "unused"})
    assert g.fingerprint((root,)) == before


def test_fingerprint_separates_different_shapes() -> None:
    g = Graph()
    n = g.intern(NodeKind.SET_DECL, (), {"name": "N"})
    m = g.intern(NodeKind.SET_DECL, (), {"name": "M"})
    assert g.fingerprint((n,)) != g.fingerprint((m,))


def test_an_attribute_cannot_hold_a_python_object() -> None:
    # R6 made structural: "the artifact is the DAG, never Python" is enforced by there being no
    # encoding for a callable, not by a reviewer noticing one.
    g = Graph()
    with pytest.raises(SchemaError, match="belongs in a child node"):
        _ = g.intern(NodeKind.SET_DECL, (), {"name": len})  # pyright: ignore[reportArgumentType]
