"""The IR node record a Python caller reads.

A node is ``(kind, children[], attrs)`` and nothing else (§3.1). Children are dependencies;
attributes are a small closed vocabulary of serializable scalars — never a Python object, never a
callable (§8.5). The core interns nodes and keeps every attribute's type apart (``True``, ``1`` and
``1.0`` are three values), so this record is a read-only view of one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NewType, TypeAlias

from einheit.form.kinds import NodeKind

__all__ = ["AttrValue", "Attrs", "Node", "NodeId"]

#: A node's identity: its index in the owning :class:`~einheit.form.graph.Graph` node table.
NodeId = NewType("NodeId", int)

#: What an attribute may hold. Deliberately narrow — anything richer belongs in a child node.
AttrValue: TypeAlias = str | int | float | bool | tuple[str | int, ...]

Attrs: TypeAlias = tuple[tuple[str, AttrValue], ...]


@dataclass(frozen=True, slots=True)
class Node:
    """One interned DAG node. Immutable, and only ever created by a ``Graph``; its attributes
    are sorted by name."""

    kind: NodeKind
    children: tuple[NodeId, ...]
    attrs: Attrs

    def get(self, name: str) -> AttrValue | None:
        """Return attribute ``name``, or ``None`` when absent."""
        for key, value in self.attrs:
            if key == name:
                return value
        return None

    def attr(self, name: str) -> AttrValue:
        """Return attribute ``name``; raise :class:`KeyError` when absent."""
        value = self.get(name)
        if value is None:
            raise KeyError(f"node {self.kind} has no attribute {name!r}")
        return value

    def str_attr(self, name: str) -> str:
        value = self.attr(name)
        if not isinstance(value, str):
            raise TypeError(f"attribute {name!r} of {self.kind} is not a string: {value!r}")
        return value

    def int_attr(self, name: str) -> int:
        value = self.attr(name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"attribute {name!r} of {self.kind} is not an int: {value!r}")
        return value
