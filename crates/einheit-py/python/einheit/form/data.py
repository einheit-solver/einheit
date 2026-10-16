"""Instance data at the bind boundary — the element vocabulary, normalization, dtype checks.

Data enters a model in exactly one place (§6.2), so this is the one place that has to decide what a
value *is*. The vocabulary is deliberately narrow and mirrors the attribute vocabulary of the IR:

* an **element** is a ``str`` or an ``int`` (never a ``bool`` and never a ``float`` — ``1 == 1.0 ==
  True`` in Python, so admitting either would make two different keys one key), or a tuple of
  elements for a member of a product set;
* a **parameter value** is an ``int`` or a ``float`` (never a ``bool``, never NaN).

Anything else is not rejected on the spot: it becomes a dtype violation in the gap report, so one
bind reports every bad value rather than the first. An integer element or value must fit in 64
bits, the core's integer.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeAlias, cast

__all__ = [
    "Elem",
    "LeafSpec",
    "ReadData",
    "Violation",
    "element_text",
    "normalize_element",
    "normalize_value",
    "read_data",
    "short",
    "to_json_element",
]

#: A set element: a scalar key, or a tuple with one component per axis of a product set.
Elem: TypeAlias = "str | int | tuple[Elem, ...]"


def normalize_element(raw: object, axes: tuple[str, ...] | None) -> Elem | None:
    """Normalize one supplied element, or return ``None`` when it is outside the vocabulary.

    ``axes`` is the axis tuple of the product underneath the set the element belongs to, or
    ``None`` when the set is not built on a product. A member of a product may be written as a
    tuple (or list) in axis order, or as a mapping keyed by axis name — a DataFrame row, say. A
    member of a one-axis product may also be written bare.
    """
    if axes is None:
        return _plain(raw)
    if isinstance(raw, Mapping):
        row = cast("Mapping[object, object]", raw)
        if any(axis not in row for axis in axes):
            return None
        return _components(tuple(row[axis] for axis in axes))
    if isinstance(raw, tuple | list):
        items = tuple(cast("tuple[object, ...] | list[object]", raw))
        if len(items) != len(axes):
            return None
        return _components(items)
    if len(axes) == 1:
        scalar = _plain(raw)
        return None if scalar is None else (scalar,)
    return None


def normalize_value(raw: object, dtype: str) -> float | None:
    """Normalize one parameter value, or return ``None`` when it does not fit ``dtype``."""
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    value = float(raw)
    if math.isnan(value):
        return None
    if dtype == "int" and not (math.isfinite(value) and value.is_integer()):
        return None
    return value


def element_text(elem: Elem) -> str:
    """The key text of an element inside a flat row or column name: ``x[u,v]``."""
    if isinstance(elem, tuple):
        return ",".join(element_text(part) for part in elem)
    return str(elem)


def to_json_element(elem: Elem) -> object:
    """An element as JSON: a tuple becomes a list, recursively."""
    if isinstance(elem, tuple):
        return [to_json_element(part) for part in elem]
    return elem


def from_json_element(raw: object) -> Elem:
    """The element a JSON value stands for — the inverse of :func:`to_json_element`."""
    elem = _plain(raw)
    if elem is None:
        raise ValueError(f"{raw!r} is not an element: a string, an integer, or a list of them")
    return elem


def _plain(raw: object) -> Elem | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if -_I64 <= raw < _I64 else None
    if isinstance(raw, str):
        return raw
    if isinstance(raw, tuple | list):
        return _components(tuple(cast("tuple[object, ...] | list[object]", raw)))
    return None


def _components(items: tuple[object, ...]) -> Elem | None:
    parts: list[Elem] = []
    for item in items:
        part = _plain(item)
        if part is None:
            return None
        parts.append(part)
    return tuple(parts)


# ---------------------------------------------------------------------- reading a bind's data ---

#: A data leaf as the core describes it: ``(name, kind, axes, dtype, scalar, local)``, where kind
#: is ``set``, ``subset`` or ``param``, and axes are the product axes a member or key carries
#: (``None`` when there are none).
LeafSpec: TypeAlias = "tuple[str, str, tuple[str, ...] | None, str, bool, bool]"

#: One dtype violation as the core takes it: ``(leaf, key, shown value, expected)``.
Violation: TypeAlias = "tuple[str, Elem | None, str, str]"

_I64 = 2**63

_Members: TypeAlias = "list[Elem] | None"


@dataclass
class ReadData:
    """A bind's data read into the vocabulary, leaf by leaf — what the Rust core binds."""

    names: list[str] = field(default_factory=lambda: list[str]())
    """Every name supplied, in the order supplied."""
    sets: dict[str, list[Elem] | None] = field(
        default_factory=lambda: dict[str, "list[Elem] | None"]()
    )
    """A set leaf's members; ``None`` when one is outside the vocabulary (the set is not bound)."""
    params: dict[str, tuple[list[tuple[Elem, float]], list[Elem]]] = field(
        default_factory=lambda: dict[str, "tuple[list[tuple[Elem, float]], list[Elem]]"]()
    )
    """A parameter leaf's entries, and the keys whose value is outside its dtype."""
    violations: list[Violation] = field(default_factory=lambda: list["Violation"]())
    local: dict[str, list[Elem] | None] = field(
        default_factory=lambda: dict[str, "list[Elem] | None"]()
    )
    """Generated members of local sets."""


def read_data(
    leaves: Sequence[LeafSpec],
    data: Mapping[str, object],
    local: Mapping[str, object] | None = None,
) -> ReadData:
    """Read the caller's ``data`` (and the generated ``local`` members) into the vocabulary.

    A value outside it is never rejected here: it becomes a dtype violation the core reports when
    the picks demand its leaf, so one bind names every bad value.
    """
    read = ReadData(names=[str(name) for name in data])
    by_name = {spec[0]: spec for spec in leaves}
    for name, raw in data.items():
        spec = by_name.get(name)
        if spec is None:
            continue
        _, kind, axes, dtype, scalar, is_local = spec
        if kind == "param":
            read.params[name] = _read_param(name, raw, axes, dtype, scalar, read.violations)
        elif not is_local:
            read.sets[name] = _read_set(name, raw, axes, read.violations)
    for name, raw in (local or {}).items():
        spec = by_name.get(name)
        if spec is not None and spec[5]:
            read.local[name] = _read_set(name, raw, spec[2], read.violations)
    return read


def _read_set(
    name: str, raw: object, axes: tuple[str, ...] | None, errors: list[Violation]
) -> list[Elem] | None:
    if isinstance(raw, str | bytes | Mapping) or not isinstance(raw, Iterable):
        errors.append((name, None, short(cast("object", raw)), "an iterable of elements"))
        return None
    expected = "a str or int element" if axes is None else f"a member with axes {axes}"
    members: dict[Elem, None] = {}
    clean = True
    for item in cast("Iterable[object]", raw):
        elem = normalize_element(item, axes)
        if elem is None:
            errors.append((name, None, short(item), expected))
            clean = False
            continue
        members[elem] = None
    # A set with a malformed member is not bound at all: evaluating the rest would let a
    # constraint family silently skip the element the data meant to include.
    return list(members) if clean else None


def _read_param(
    name: str,
    raw: object,
    axes: tuple[str, ...] | None,
    dtype: str,
    scalar: bool,
    errors: list[Violation],
) -> tuple[list[tuple[Elem, float]], list[Elem]]:
    values: dict[Elem, float] = {}
    invalid: list[Elem] = []
    if scalar and not isinstance(raw, Mapping):
        raw = {(): raw}
    if not isinstance(raw, Mapping):
        errors.append((name, None, short(raw), "a mapping from index to value"))
        return [], []
    expected = f"a {dtype} value"
    for raw_key, raw_value in cast("Mapping[object, object]", raw).items():
        key = () if scalar and raw_key == () else normalize_element(raw_key, axes)
        if key is None:
            errors.append((name, None, short(raw_key), "an index element"))
            continue
        value = normalize_value(raw_value, dtype)
        if value is None:
            errors.append((name, key, short(raw_value), expected))
            invalid.append(key)
            continue
        values[key] = value
    return list(values.items()), invalid


def short(value: object) -> str:
    """``repr`` of a value, cut to 80 characters — how a report shows what it could not read."""
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."
