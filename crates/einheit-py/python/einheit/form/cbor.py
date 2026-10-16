"""Deterministically encoded CBOR — the binary encoding of the einheit_form artifact (§8.3).

RFC 8949 §4.2.1 defines *core deterministic encoding*: every value has exactly one encoding, so
equal values give equal bytes and a hash of the bytes is a hash of the value. The encoder and the
strict decoder are the Rust core's (``einheit.form._core``); this module hands them Python values:

* :func:`dumps` writes only the deterministic form — shortest heads, definite lengths, map keys
  sorted by the bytes of their encodings, and each float in the shortest of half/single/double
  precision that holds it exactly;
* :func:`loads` accepts only the deterministic form, so one model has one file.

The vocabulary is the artifact's and nothing more: integers (64-bit), text, byte strings, arrays,
maps, ``false``/``true``/``null``, finite and infinite floats (never NaN), and tag 55799 — the
self-describing prefix a file opens with.
"""

from __future__ import annotations

from dataclasses import dataclass

from einheit.form import _core
from einheit.form.errors import EinheitFormError

__all__ = ["SELF_DESCRIBE", "CborError", "Tagged", "dumps", "loads"]

#: RFC 8949 §3.4.6: tag 55799 marks a CBOR item; its encoding ``d9 d9 f7`` doubles as file magic.
SELF_DESCRIBE = 55799


class CborError(EinheitFormError):
    """Bytes that are not deterministically encoded CBOR within the artifact's vocabulary."""


@dataclass(frozen=True, slots=True)
class Tagged:
    """A tagged item — in this format only ever the self-describe tag around a whole file."""

    tag: int
    value: object


def dumps(value: object) -> bytes:
    """The deterministic encoding of ``value``: ``None``, a bool, an int, a float, text, bytes, a
    list or tuple, a mapping, or a :class:`Tagged` item."""
    return _core.cbor_dumps(value)


def loads(data: bytes) -> object:
    """Decode one deterministically encoded item; anything else raises :class:`CborError`.

    Arrays decode to lists, except as (part of) a map key, where they decode to tuples so the key
    is hashable.
    """
    return _core.cbor_loads(data)
