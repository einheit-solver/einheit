"""de Bruijn binder abstraction, exercised directly on the graph.

These are the properties the whole modeling surface will lean on, so they are tested against
:class:`Graph` rather than through a builder — a builder bug and an abstraction bug should not be
able to hide behind each other.
"""

from __future__ import annotations

from einheit.form import Graph, NodeKind
from einheit.form.node import NodeId


def _skeleton(g: Graph) -> tuple[NodeId, NodeId]:
    """A set to bind over and a variable to index — the minimum needed to write a Sum."""
    items = g.intern(NodeKind.SET_DECL, (), {"name": "Items"})
    x = g.intern(NodeKind.VAR_DECL, (items,), {"name": "x", "vtype": "cont", "lb": 0.0, "ub": 1.0})
    return items, x


def test_abstraction_closes_a_free_occurrence() -> None:
    g = Graph()
    items, x = _skeleton(g)
    uid = g.fresh_uid()
    body = g.intern(NodeKind.VAR_ACCESS, (x, g.free_sym(uid)))

    closed = g.abstract(body, uid)

    occurrence = g.node(g.node(closed).children[1])
    assert occurrence.kind is NodeKind.INDEX_SYM
    assert occurrence.int_attr("debruijn") == 0
    assert occurrence.children == ()  # no name, no set — only the index
    # The binder-owning node the caller goes on to build accepts the closed body.
    assert g.node(g.intern(NodeKind.SUM, (items, closed))).kind is NodeKind.SUM


def test_abstraction_leaves_other_symbols_free() -> None:
    g = Graph()
    _, x = _skeleton(g)
    mine, theirs = g.fresh_uid(), g.fresh_uid()
    body = g.intern(
        NodeKind.ARITH,
        (
            g.intern(NodeKind.VAR_ACCESS, (x, g.free_sym(mine))),
            g.intern(NodeKind.VAR_ACCESS, (x, g.free_sym(theirs))),
        ),
        {"op": "add"},
    )

    closed = g.abstract(body, mine)

    left, right = (g.node(c) for c in g.node(closed).children)
    assert g.node(left.children[1]).int_attr("debruijn") == 0
    assert g.node(right.children[1]).get("free") == theirs


def test_an_occurrence_under_an_inner_binder_comes_out_deeper() -> None:
    # The symbol is used inside a nested Sum's *body*, so closing over it from outside has to see
    # one binder in between. Getting this wrong is the classic capture bug.
    g = Graph()
    items, x = _skeleton(g)
    outer = g.fresh_uid()
    inner = g.intern(
        NodeKind.ARITH,
        (
            g.intern(NodeKind.VAR_ACCESS, (x, g.bound_sym(0))),  # the inner sum's own binder
            g.intern(NodeKind.VAR_ACCESS, (x, g.free_sym(outer))),  # still open
        ),
        {"op": "add"},
    )
    nested = g.intern(NodeKind.SUM, (items, inner))

    closed = g.abstract(nested, outer)

    depths = {
        g.node(n).int_attr("debruijn")
        for n in g.reachable((closed,))
        if g.node(n).kind is NodeKind.INDEX_SYM
    }
    assert depths == {0, 1}


def test_a_binders_domain_is_outside_its_own_scope() -> None:
    # Child 0 of a binder-owning node is the domain it ranges over. A symbol used there belongs to
    # an *enclosing* binder, so abstraction must not deepen it — otherwise a set expression could
    # capture the very binder it defines.
    g = Graph()
    items, x = _skeleton(g)
    uid = g.fresh_uid()
    filtered = g.intern(
        NodeKind.SET_FILTER,
        (items, g.intern(NodeKind.REL, (g.bound_sym(0), g.free_sym(uid)), {"op": "eq"})),
    )
    summed = g.intern(NodeKind.SUM, (filtered, g.intern(NodeKind.VAR_ACCESS, (x, g.bound_sym(0)))))

    closed = g.abstract(summed, uid)

    # Reached through Sum's child 0 (no deepening) then the filter's body (one binder): index 1.
    pred = g.node(g.node(g.node(closed).children[0]).children[1])
    assert g.node(pred.children[1]).int_attr("debruijn") == 1


def test_alpha_equivalent_graphs_agree_on_the_fingerprint() -> None:
    def build(decoys: int) -> tuple[Graph, NodeId]:
        g = Graph()
        items, x = _skeleton(g)
        for _ in range(decoys):
            _ = g.free_sym(g.fresh_uid())  # shifts every later uid; stays unreachable
        uid = g.fresh_uid()
        body = g.abstract(g.intern(NodeKind.VAR_ACCESS, (x, g.free_sym(uid))), uid)
        total = g.intern(NodeKind.SUM, (items, body))
        return g, g.intern(NodeKind.OBJECTIVE, (total,), {"sense": "min"})

    prints = {g.fingerprint((root,)) for g, root in (build(n) for n in range(5))}
    assert len(prints) == 1


def test_abstraction_is_idempotent_once_nothing_is_free() -> None:
    g = Graph()
    _, x = _skeleton(g)
    uid = g.fresh_uid()
    closed = g.abstract(g.intern(NodeKind.VAR_ACCESS, (x, g.free_sym(uid))), uid)
    assert g.abstract(closed, uid) == closed
