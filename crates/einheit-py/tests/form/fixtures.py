"""A shared worked model — the network-flow example from the design epic (§5.1).

It is deliberately the *hard* case for the IR: a parametric filter (``A.where(a.head == n)``) nested
inside a sum inside a constraint family, so the binder machinery is exercised at two depths with a
symbol that stays free across a whole subexpression.
"""

from __future__ import annotations

import math

from einheit.form import Model


def network_flow(*, name: str = "freight", binders_first: bool = False) -> Model:
    """Build the min-cost flow model.

    ``binders_first`` flips the *order* in which the two binder symbols are allocated. That changes
    every free-symbol uid and nothing else, so the two models are alpha-equivalent and must produce
    the same fingerprint.
    """
    m = Model(name)
    nodes = m.set("Nodes")
    pairs = m.productset(tail=nodes, head=nodes)
    arcs = m.subset(pairs, "Arcs")

    cap = m.param("cap", index=arcs, default=math.inf)
    cost = m.param("cost", index=arcs)
    balance = m.param("balance", index=nodes)
    flow = m.var("x", index=arcs, lb=0.0)

    if binders_first:
        arc = arcs.element()
        node = nodes.element()
    else:
        node = nodes.element()
        arc = arcs.element()

    inflow = m.sum(arc, flow[arc], over=arcs.where(arc, arc.head == node))
    outflow = m.sum(arc, flow[arc], over=arcs.where(arc, arc.tail == node))
    m.add(m.forall(node, inflow - outflow == balance[node], name="conserve"))

    capped = arcs.element()
    m.add(m.forall(capped, flow[capped] <= cap[capped], name="capacity"))

    priced = arcs.element()
    m.minimize(m.sum(priced, cost[priced] * flow[priced]))
    return m


def network_flow_data() -> dict[str, object]:
    """A three-node instance of :func:`network_flow`: ship two units from ``a`` to ``c``.

    ``cap`` is supplied only on ``(a, b)``; the other arcs take its ``+inf`` default. The optimum
    routes both units along the direct arc ``(a, c)`` only if it is cheaper than the two-hop path —
    here it is not (3 vs 1 + 1), and ``(a, b)``'s capacity of 1 splits the flow: cost 2 + 3 = 5.
    """
    return {
        "Nodes": ["a", "b", "c"],
        "Arcs": [("a", "b"), ("b", "c"), ("a", "c")],
        "cap": {("a", "b"): 1.0},
        "cost": {("a", "b"): 1.0, ("b", "c"): 1.0, ("a", "c"): 3.0},
        "balance": {"a": -2.0, "b": 0.0, "c": 2.0},
    }
