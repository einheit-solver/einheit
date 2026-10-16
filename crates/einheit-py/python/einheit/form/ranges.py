"""The range an expression can take, from its variables' declared bounds — interval arithmetic.

Used where a structure must know how far an argument can reach before any data exists: a port
given an expression keeps its declared bounds only as rows the argument does not already imply.
Anything whose value depends on data (a parameter, a sum over a set) has an unknown range here —
``(-inf, inf)`` — because the data is not bound yet.
"""

from __future__ import annotations

import math

from einheit.form.graph import Graph
from einheit.form.kinds import NodeKind
from einheit.form.node import Node, NodeId

__all__ = ["implied_range"]

Range = tuple[float, float]
_UNKNOWN: Range = (-math.inf, math.inf)


def implied_range(graph: Graph, node_id: NodeId) -> Range:
    """The interval ``node_id`` lies in for every value of its variables within their bounds."""
    node = graph.node(node_id)
    if node.kind is NodeKind.CONST:
        value = _number(node, "value")
        return value, value
    if node.kind is NodeKind.VAR_ACCESS:
        decl = graph.node(node.children[0])
        return _number(decl, "lb"), _number(decl, "ub")
    if node.kind is not NodeKind.ARITH:
        return _UNKNOWN
    op = node.str_attr("op")
    parts = [implied_range(graph, child) for child in node.children]
    if op == "neg":
        low, high = parts[0]
        return -high, -low
    (a0, a1), (b0, b1) = parts
    if op == "add":
        return a0 + b0, a1 + b1
    if op == "sub":
        return a0 - b1, a1 - b0
    if op == "mul":
        return _times(parts[0], parts[1])
    if op == "div" and b0 == b1 and b0 != 0:
        return _times(parts[0], (1 / b0, 1 / b0))
    return _UNKNOWN


def _number(node: Node, name: str) -> float:
    value = node.attr(name)
    assert isinstance(value, int | float) and not isinstance(value, bool)
    return float(value)


def _times(a: Range, b: Range) -> Range:
    # 0 · ∞ is 0 here: a variable fixed at zero contributes nothing, however wide the other side.
    products = [0.0 if 0 in (p, q) else p * q for p in a for q in b]
    return min(products), max(products)
