"""The model graph — the core's hash-consed DAG, with Python handles onto its nodes.

Every model is interned in a :class:`Graph`, an arena the Rust core owns (``einheit.form._core``,
the architecture page ``ir``): interning, binder abstraction, binder hygiene, the canonical order
and the fingerprint all run there, so a model built in Python and one built with the core's Rust
builder are the same nodes. This class adds what a Python caller reads: :class:`Node` records,
kept once per node, and the ids typed as :data:`NodeId`.

**Interning.** A node is keyed by ``(kind, children, attributes)``, so structurally equal nodes
*are* one node. Attribute values keep their Python type: ``True``, ``1`` and ``1.0`` are three
values, though Python calls them equal.

**Binders.** A binder-owning node (``SetFilter``, ``Sum``, ``ConstraintFam``) ranges over its child
0, and an occurrence is an ``IndexSym`` holding its de Bruijn index. A body is built with a *free*
symbol and closed by :meth:`Graph.abstract` when its binder is created, so models that differ only
in binder names intern to the same nodes.

**Canonical order.** :meth:`Graph.reachable` is the deterministic post-order walk from the roots
that the model file numbers its nodes by, so the file and the fingerprint depend on the model's
shape alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import cast

from einheit.form import _core
from einheit.form.kinds import NodeKind
from einheit.form.node import Attrs, AttrValue, Node, NodeId

__all__ = ["Graph", "check_binder_hygiene", "free_symbols"]


class Graph(_core.Graph):
    """An arena of interned nodes. Every :class:`~einheit.form.model.Model` owns one."""

    __slots__ = ("_records", "core_cache")

    def __init__(self) -> None:
        super().__init__()
        self._records: list[Node | None] = []
        self.core_cache: dict[tuple[NodeId, ...], object] = {}
        """The Rust core's decoding of a sub-DAG, by its roots — kept by the bind wrapper. A node
        never changes once interned, so the sub-DAG under a set of roots never changes either."""

    def node(self, node_id: NodeId) -> Node:
        """The node record for ``node_id``."""
        records = self._records
        if node_id < len(records):
            found = records[node_id]
            if found is not None:
                return found
        kind, children, attrs = self._raw(node_id)
        record = Node(
            kind=NodeKind(kind),
            children=cast("tuple[NodeId, ...]", children),
            attrs=cast("Attrs", attrs),
        )
        if node_id >= len(records):
            records.extend([None] * (node_id + 1 - len(records)))
        records[node_id] = record
        return record

    def intern(
        self,
        kind: NodeKind,
        children: Sequence[NodeId] = (),
        attrs: Mapping[str, AttrValue] | None = None,
    ) -> NodeId:
        """Return the id of the node ``(kind, children, attrs)``, creating it only if new."""
        return NodeId(self._intern(kind.value, children, attrs))

    def free_sym(self, uid: int) -> NodeId:
        """The open (construction-time) occurrence of binder symbol ``uid``."""
        return NodeId(self._free_sym(uid))

    def bound_sym(self, debruijn: int) -> NodeId:
        """The closed occurrence bound by the ``debruijn``-th enclosing binder (0 = innermost)."""
        return NodeId(self._bound_sym(debruijn))

    def abstract(self, body: NodeId, uid: int) -> NodeId:
        """Close ``body`` over free symbol ``uid``, replacing it by its de Bruijn occurrence: an
        occurrence under ``j`` further binders inside ``body`` becomes index ``j``."""
        return NodeId(self._abstract(body, uid))

    def reachable(self, roots: Iterable[NodeId]) -> list[NodeId]:
        """Every node reachable from ``roots``, in deterministic post-order (children first)."""
        return cast("list[NodeId]", self._reachable(tuple(roots)))

    def fingerprint(self, roots: Sequence[NodeId]) -> str:
        """The SHA-256 (hex) of the canonical encoding of the sub-DAG under ``roots``.

        Alpha-equivalent models encode to byte-identical files, hence identical fingerprints.
        """
        return self._fingerprint(roots)

    def splice(
        self,
        source: Graph,
        roots: Sequence[NodeId],
        instance: str,
        replace: Mapping[NodeId, NodeId],
        inline: Mapping[NodeId, NodeId],
        substitute: Mapping[NodeId, NodeId],
    ) -> dict[NodeId, NodeId]:
        """Copy the sub-DAG under ``roots`` from ``source`` into this graph for one instance (see
        :func:`einheit.form.structure.splice`)."""
        copied = self._splice(source, roots, instance, replace, inline, substitute)
        return cast("dict[NodeId, NodeId]", copied)


def check_binder_hygiene(graph: Graph, roots: Iterable[NodeId]) -> None:
    """Raise :class:`~einheit.form.errors.BinderHygieneError` if an occurrence under ``roots`` is
    open (a symbol escaped the expression meant to bind it) or dangling (its index points past
    every enclosing binder). Checked when a statement is built, so the error lands on the line
    that wrote it."""
    graph._check_hygiene(tuple(roots))  # pyright: ignore[reportPrivateUsage]


def free_symbols(graph: Graph, roots: Iterable[NodeId]) -> set[int]:
    """The uids of every open binder symbol under ``roots`` (empty for a closed sub-DAG)."""
    return graph._free_symbols(tuple(roots))  # pyright: ignore[reportPrivateUsage]
