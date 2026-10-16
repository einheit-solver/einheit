"""The symbolic surface — thin, *hostile* handles onto DAG nodes (§3.3, §3.4).

Every modeling operation builds a node; none of them evaluates (R3). The wrappers here are what the
user actually touches, and their most important feature is what they *refuse* to do: a symbolic
object has no truth value, no length, no iteration, and no numeric value (R7). That refusal is what
makes the tracing sugar of §5.3 safe to add later — a construct that would need to evaluate a
symbol fails loudly at trace time instead of silently folding to a constant.

The wrappers are stateless views: two handles onto the same interned node are interchangeable, and
none of them own anything the graph does not already hold.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import NoReturn, TypeAlias, overload

from einheit.form.errors import SymbolicValueError, TypeMismatchError
from einheit.form.graph import Graph
from einheit.form.kinds import NodeKind
from einheit.form.node import NodeId

__all__ = [
    "ElementExpr",
    "Expr",
    "IndicatorExpr",
    "ParamRef",
    "RelExpr",
    "SetExpr",
    "Symbolic",
    "VarRef",
    "traces_to",
]

_ARITH_OPS = ("add", "sub", "mul", "div", "neg")
_REL_OPS = ("eq", "ne", "le", "lt", "ge", "gt")

#: What may stand on either side of an arithmetic or relational operator.
Operand: TypeAlias = "Expr | int | float"
#: What may index a declaration: one element, or one per axis of its product index set.
IndexKey: TypeAlias = "ElementExpr | tuple[ElementExpr, ...]"


class Symbolic:
    """Base handle onto a node. Hostile to every concrete-value protocol."""

    __slots__ = ("_graph", "_node_id")

    def __init__(self, graph: Graph, node_id: NodeId) -> None:
        self._graph = graph
        self._node_id = node_id

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def node_id(self) -> NodeId:
        return self._node_id

    @property
    def kind(self) -> NodeKind:
        return self._graph.node(self._node_id).kind

    def __repr__(self) -> str:
        return f"<{type(self).__name__} %{self._node_id} {self.kind}>"

    # --- R7: hostility to imperative misuse -------------------------------------------------

    def __bool__(self) -> bool:
        raise SymbolicValueError(
            f"{type(self).__name__} has no truth value — it is a model node, not data. "
            "A comparison of symbols builds a Rel node; it never branches."
        )

    def __iter__(self) -> Iterator[NoReturn]:
        raise SymbolicValueError(
            f"{type(self).__name__} is not iterable — a set's elements are instance data, "
            "unknown at modeling time. Bind a symbol with `set.element()` instead."
        )

    def __len__(self) -> int:
        raise SymbolicValueError(f"{type(self).__name__} has no length at modeling time")

    def __int__(self) -> int:
        raise SymbolicValueError(f"{type(self).__name__} has no integer value at modeling time")

    def __float__(self) -> float:
        raise SymbolicValueError(f"{type(self).__name__} has no float value at modeling time")

    def __index__(self) -> int:
        raise SymbolicValueError(f"{type(self).__name__} cannot be used as an index")

    def __contains__(self, item: object) -> bool:
        raise SymbolicValueError(
            f"membership in a {type(self).__name__} is an obligation checked at bind time, "
            "not a modeling-time question"
        )


class SetExpr(Symbolic):
    """A set-valued node: a declaration, a subset, a product, a filter, a union/intersection."""

    __slots__ = ()

    def element(self) -> ElementExpr:
        """A fresh binder symbol ranging over this set (§5.1)."""
        uid = self._graph.fresh_uid()
        return ElementExpr(self._graph, self._graph.free_sym(uid), self._node_id, uid=uid)

    @overload
    def where(self, binder: ElementExpr, pred: RelExpr) -> SetExpr: ...

    @overload
    def where(self, binder: Callable[[ElementExpr], RelExpr]) -> SetExpr: ...

    def where(
        self, binder: ElementExpr | Callable[[ElementExpr], RelExpr], pred: RelExpr | None = None
    ) -> SetExpr:
        """The derived subset ``{binder ∈ self : pred}`` (§4.3) — one node, not one per element.

        ``A.where(lambda a: a.head == n)`` is shorthand for ``a = A.element(); A.where(a, …)`` and
        builds the same node: the lambda runs once, on a fresh symbol, and is then dead.
        """
        if pred is None:
            if isinstance(binder, ElementExpr) or not callable(binder):
                raise TypeMismatchError("where() takes a binder and a predicate, or one function")
            symbol = self.element()
            return self.where(symbol, binder(symbol))
        if not isinstance(binder, ElementExpr):
            raise TypeMismatchError("where(binder, predicate) takes a symbol from set.element()")
        binder.require_free("a filter binder")
        if not traces_to(self._graph, self._node_id, binder.set_id):
            raise TypeMismatchError("filter binder does not range over the set being filtered")
        if any(
            self._graph.node(n).kind is NodeKind.VAR_ACCESS
            for n in self._graph.reachable((pred.node_id,))
        ):
            raise TypeMismatchError(
                "a filter predicate cannot depend on a decision variable — which elements a set "
                "holds is decided by data, never by the solve"
            )
        body = self._graph.abstract(pred.node_id, binder.uid)
        return SetExpr(self._graph, self._graph.intern(NodeKind.SET_FILTER, (self._node_id, body)))

    def __sub__(self, other: SetExpr) -> SetExpr:
        """``A - B``: the members of ``A`` that no member of ``B`` equals.

        Built from existing kinds — ``A.where(a, card(B.where(b, b == a)) == 0)`` — so it is no
        format change; bind hashes ``B`` once when it is closed. ``B`` must hold ``A``'s kind of
        element: a subset or filter of the same set.
        """
        _require_comparable(self._graph, self._node_id, other.node_id, "A - B")
        return self.where(lambda a: _count_equal(other, a) == 0)

    def __getitem__(self, key: str | int | tuple[str | int, ...]) -> ElementExpr:
        """``N["hub"]`` → an ``ElementRef`` carrying the obligation *"hub" ∈ data(N)* (§3.3)."""
        lit = self._graph.intern(NodeKind.ELEMENT_LIT, (), {"key": key})
        ref = self._graph.intern(NodeKind.ELEMENT_REF, (self._node_id, lit))
        return ElementExpr(self._graph, ref, self._node_id)

    @property
    def axes(self) -> tuple[str, ...]:
        """The axis names of this set's underlying product, or ``()`` when it is not a product."""
        product = product_of(self._graph, self._node_id)
        if product is None:
            return ()
        names = self._graph.node(product).attr("axes")
        return tuple(str(name) for name in names) if isinstance(names, tuple) else ()


class ElementExpr(Symbolic):
    """An element-valued node: a binder occurrence, a literal reference, or an axis projection."""

    __slots__ = ("_set_id", "_uid")

    def __init__(
        self, graph: Graph, node_id: NodeId, set_id: NodeId, *, uid: int | None = None
    ) -> None:
        super().__init__(graph, node_id)
        self._set_id = set_id
        self._uid = uid

    @property
    def set_id(self) -> NodeId:
        """The set this element ranges over — the basis of every index type-check."""
        return self._set_id

    @property
    def uid(self) -> int:
        """This binder symbol's identity. Only free symbols have one."""
        if self._uid is None:
            raise TypeMismatchError("this element expression is not a binder symbol")
        return self._uid

    def require_free(self, role: str) -> None:
        """Reject anything but an unbound binder symbol in a binder position."""
        if self._uid is None:
            raise TypeMismatchError(
                f"{role} must be a symbol from `set.element()`, got {self.kind}"
            )

    def within(self, members: SetExpr) -> RelExpr:
        """The relation *this element is a member of ``members``* — a data predicate for a
        filter or a ``when=``, built as ``card(members.where(b, b == self)) >= 1``."""
        _require_comparable(self._graph, self._set_id, members.node_id, "e.within(B)")
        return _count_equal(members, self) >= 1

    def proj(self, axis: str) -> ElementExpr:
        """Project onto a named axis of the underlying product set (§4.2)."""
        product = product_of(self._graph, self._set_id)
        if product is None:
            raise TypeMismatchError(
                f"cannot project axis {axis!r}: this element's set is not built on a product"
            )
        node = self._graph.node(product)
        names = node.attr("axes")
        axes = tuple(str(name) for name in names) if isinstance(names, tuple) else ()
        if axis not in axes:
            raise TypeMismatchError(f"unknown axis {axis!r}; the product's axes are {axes}")
        factor = node.children[axes.index(axis)]
        projected = self._graph.intern(NodeKind.PROJECT, (self._node_id,), {"axis": axis})
        return ElementExpr(self._graph, projected, factor)

    def __getattr__(self, name: str) -> ElementExpr:
        """``a.head`` is sugar for ``a.proj("head")`` — and raises on an unknown axis."""
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self.proj(name)
        except TypeMismatchError as exc:
            raise AttributeError(f"{name!r} is not an axis of this element's set") from exc

    # --- comparisons build Rel nodes, never bools (§3.4) ------------------------------------

    def __eq__(self, rhs: object) -> RelExpr:  # pyright: ignore[reportIncompatibleMethodOverride]
        return _element_rel(self, rhs, "eq")

    def __ne__(self, rhs: object) -> RelExpr:  # pyright: ignore[reportIncompatibleMethodOverride]
        return _element_rel(self, rhs, "ne")


class Expr(Symbolic):
    """A scalar-valued node: a parameter/variable access, a constant, arithmetic, or a sum."""

    __slots__ = ()

    def __add__(self, other: Operand) -> Expr:
        return _arith(self._graph, "add", self._node_id, _coerce(self._graph, other))

    def __radd__(self, other: Operand) -> Expr:
        return _arith(self._graph, "add", _coerce(self._graph, other), self._node_id)

    def __sub__(self, other: Operand) -> Expr:
        return _arith(self._graph, "sub", self._node_id, _coerce(self._graph, other))

    def __rsub__(self, other: Operand) -> Expr:
        return _arith(self._graph, "sub", _coerce(self._graph, other), self._node_id)

    def __mul__(self, other: Operand) -> Expr:
        return _arith(self._graph, "mul", self._node_id, _coerce(self._graph, other))

    def __rmul__(self, other: Operand) -> Expr:
        return _arith(self._graph, "mul", _coerce(self._graph, other), self._node_id)

    def __truediv__(self, other: Operand) -> Expr:
        return _arith(self._graph, "div", self._node_id, _coerce(self._graph, other))

    def __rtruediv__(self, other: Operand) -> Expr:
        return _arith(self._graph, "div", _coerce(self._graph, other), self._node_id)

    def __neg__(self) -> Expr:
        node = self._graph.intern(NodeKind.ARITH, (self._node_id,), {"op": "neg"})
        return Expr(self._graph, node)

    def __le__(self, other: Operand) -> RelExpr:
        return _rel(self, other, "le")

    def __lt__(self, other: Operand) -> RelExpr:
        return _rel(self, other, "lt")

    def __ge__(self, other: Operand) -> RelExpr:
        return _rel(self, other, "ge")

    def __gt__(self, other: Operand) -> RelExpr:
        return _rel(self, other, "gt")

    def __eq__(self, rhs: object) -> RelExpr:  # pyright: ignore[reportIncompatibleMethodOverride]
        return _rel(self, _operand(rhs), "eq")

    def __ne__(self, rhs: object) -> RelExpr:  # pyright: ignore[reportIncompatibleMethodOverride]
        return _rel(self, _operand(rhs), "ne")

    def implies(self, relation: RelExpr) -> IndicatorExpr:
        """``self = 1 ⇒ relation``, for a binary ``self``: a binary variable, or one minus one
        (``(1 - z).implies(x == 0)`` holds the relation where ``z = 0``).

        An indicator constraint, enforced by the consumer rather than written as rows, so it needs
        no bound on the relation. It is a formulation's statement (``f.add``, ``f.forall``); a
        model states an implication as the ``Implication`` structure.
        """
        if relation.graph.node(relation.node_id).kind is not NodeKind.REL:
            raise TypeMismatchError("implies() takes a relation: a <= b, a >= b or a == b")
        node = self._graph.intern(NodeKind.INDICATOR, (self._node_id, relation.node_id))
        return IndicatorExpr(self._graph, node)


class RelExpr(Symbolic):
    """A relation node — the body of a constraint, or a filter predicate."""

    __slots__ = ()


class IndicatorExpr(Symbolic):
    """``condition = 1 ⇒ relation`` — the body of a formulation's constraint, enforced natively
    by the consumer (see :meth:`Expr.implies`)."""

    __slots__ = ()

    @property
    def relation(self) -> RelExpr:
        return RelExpr(self._graph, self._graph.node(self._node_id).children[1])


class ParamRef(Symbolic):
    """A handle onto a ``ParamDecl``; indexing it builds a ``ParamAccess`` (§3.3)."""

    __slots__ = ()

    @property
    def index_set(self) -> NodeId:
        return self._graph.node(self._node_id).children[0]

    def __getitem__(self, key: IndexKey) -> Expr:
        children = _index_children(self._graph, self._node_id, self.index_set, key)
        return Expr(self._graph, self._graph.intern(NodeKind.PARAM_ACCESS, children))


class VarRef(Symbolic):
    """A handle onto a ``VarDecl``; indexing it builds a ``VarAccess``."""

    __slots__ = ()

    @property
    def index_set(self) -> NodeId:
        return self._graph.node(self._node_id).children[0]

    def __getitem__(self, key: IndexKey) -> Expr:
        children = _index_children(self._graph, self._node_id, self.index_set, key)
        return Expr(self._graph, self._graph.intern(NodeKind.VAR_ACCESS, children))


# ------------------------------------------------------------------ set-typing helpers -------


def traces_to(graph: Graph, set_id: NodeId, ancestor: NodeId) -> bool:
    """Whether ``set_id`` is ``ancestor`` or a restriction of it (a subset/filter chain, §4.1)."""
    current = set_id
    while True:
        if current == ancestor:
            return True
        node = graph.node(current)
        if node.kind in (NodeKind.SET_SUBSET, NodeKind.SET_FILTER):
            current = node.children[0]
            continue
        return False


def product_of(graph: Graph, set_id: NodeId) -> NodeId | None:
    """The ``SetProduct`` in ``set_id``'s ancestor chain, if any — the source of axis names."""
    current = set_id
    while True:
        node = graph.node(current)
        if node.kind is NodeKind.SET_PRODUCT:
            return current
        if node.kind in (NodeKind.SET_SUBSET, NodeKind.SET_FILTER):
            current = node.children[0]
            continue
        return None


# ------------------------------------------------------------------ internal builders --------


def _operand(value: object) -> Operand:
    """Narrow an arbitrary right-hand side to something an operator may relate to."""
    if isinstance(value, Expr):
        return value
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeMismatchError(f"cannot relate an expression to {type(value).__name__}")
    return value


def _coerce(graph: Graph, value: Operand) -> NodeId:
    if isinstance(value, Expr):
        return value.node_id
    if isinstance(value, bool):
        raise TypeMismatchError("a bool is not a modeling constant; use 0 or 1")
    return graph.intern(NodeKind.CONST, (), {"value": float(value)})


def _arith(graph: Graph, op: str, left: NodeId, right: NodeId) -> Expr:
    assert op in _ARITH_OPS
    return Expr(graph, graph.intern(NodeKind.ARITH, (left, right), {"op": op}))


def _rel(left: Expr, right: Operand, op: str) -> RelExpr:
    assert op in _REL_OPS
    graph = left.graph
    node = graph.intern(NodeKind.REL, (left.node_id, _coerce(graph, right)), {"op": op})
    return RelExpr(graph, node)


def _element_rel(left: ElementExpr, right: object, op: str) -> RelExpr:
    if not isinstance(right, ElementExpr):
        raise TypeMismatchError(
            "an element can only be compared to another element; compare literals via `S[key]`"
        )
    graph = left.graph
    node = graph.intern(NodeKind.REL, (left.node_id, right.node_id), {"op": op})
    return RelExpr(graph, node)


def _index_children(
    graph: Graph, decl: NodeId, index_set: NodeId, key: IndexKey
) -> tuple[NodeId, ...]:
    """Type-check an index expression against a declaration's index set and lay out its children."""
    name = graph.node(decl).str_attr("name")
    if isinstance(key, ElementExpr):
        if not traces_to(graph, key.set_id, index_set):
            raise TypeMismatchError(f"index of {name!r} does not range over its index set")
        return (decl, key.node_id)
    product = product_of(graph, index_set)
    if product is None:
        raise TypeMismatchError(f"{name!r} is indexed by a plain set; pass a single element")
    factors = graph.node(product).children
    if len(key) != len(factors):
        raise TypeMismatchError(
            f"{name!r} is indexed by a {len(factors)}-axis product; got {len(key)} indices"
        )
    for component, factor in zip(key, factors, strict=True):
        if not traces_to(graph, component.set_id, factor):
            raise TypeMismatchError(f"an index of {name!r} does not range over its axis")
    return (decl, *(component.node_id for component in key))


def _element_root(graph: Graph, set_id: NodeId) -> NodeId:
    """The set whose kind of element ``set_id`` holds: through subsets and filters to a
    declaration or a product."""
    node = graph.node(set_id)
    while node.kind in (NodeKind.SET_SUBSET, NodeKind.SET_FILTER):
        set_id = node.children[0]
        node = graph.node(set_id)
    return set_id


def _require_comparable(graph: Graph, a: NodeId, b: NodeId, what: str) -> None:
    if _element_root(graph, a) != _element_root(graph, b):
        raise TypeMismatchError(
            f"{what} compares members of both sets, so they must hold the same kind of element "
            "(subsets or filters of one set)"
        )


def _count_equal(members: SetExpr, element: ElementExpr) -> Expr:
    """``Σ_{b ∈ members, b = element} 1`` — how many members equal ``element`` (0 or 1)."""
    graph = members.graph
    one = graph.intern(NodeKind.CONST, (), {"value": 1.0})
    equal = members.where(lambda b: b == element)
    return Expr(graph, graph.intern(NodeKind.SUM, (equal.node_id, one)))
