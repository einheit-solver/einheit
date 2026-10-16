"""The kind set is the language's vocabulary, and the core holds its schema — these tests keep the
Python names and the core's kinds one set."""

from __future__ import annotations

from einheit.form import FORMAT_VERSION, NodeKind, _core


def test_every_kind_is_a_kind_of_the_core() -> None:
    # A name the core does not know could never be interned; a kind the core has and Python lacks
    # could never be written from Python.
    assert {str(kind) for kind in NodeKind} == set(_core.KINDS)


def test_kind_set_size_is_the_documented_closed_set() -> None:
    # The size is asserted on purpose: adding a kind is a format-version event (§8.4), so it has
    # to break a test rather than slip in.
    assert len(NodeKind) == 27


def test_the_format_version_is_the_cores() -> None:
    assert FORMAT_VERSION == _core.FORMAT_VERSION
