"""The artifact: deterministic CBOR, the canonical model file, its JSON twin, data.

The acceptance bar is **byte identity**: alpha-equivalent models produce the same file, not merely
the same hash of a normalised view — and the decoder accepts only that one file, so the fingerprint
names exactly one model.
"""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import cast

import pytest

from cross_language import open_declaration
from einheit.form import FORMAT_VERSION, Model, SchemaError
from einheit.form.cbor import SELF_DESCRIBE, CborError, Tagged, dumps, loads
from einheit.form.codec import (
    ArtifactError,
    decode_data,
    decode_data_json,
    decode_model,
    encode_model,
)
from fixtures import network_flow, network_flow_data
from test_fingerprint_property import _build  # pyright: ignore[reportPrivateUsage]

# ---------------------------------------------------------------------- deterministic CBOR ---


@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        (0, "00"),
        (23, "17"),
        (24, "1818"),
        (256, "190100"),
        (-1, "20"),
        (-500, "3901f3"),
        (0.0, "f90000"),
        (-0.0, "f98000"),
        (1.5, "f93e00"),
        (math.inf, "f97c00"),
        (100000.0, "fa47c35000"),
        (0.1, "fb3fb999999999999a"),
        ("a", "6161"),
        (b"\x01", "4101"),
        ([1, "a"], "82016161"),
        (True, "f5"),
        (None, "f6"),
    ],
)
def test_each_value_has_one_encoding(value: object, encoded: str) -> None:
    assert dumps(value).hex() == encoded
    assert loads(bytes.fromhex(encoded)) == value


def test_map_keys_are_sorted_by_their_encoding() -> None:
    # Shorter encodings first, then bytewise: "b" sorts before "aa".
    assert dumps({"aa": 1, "b": 2}).hex() == "a2616202626161" + "01"


@pytest.mark.parametrize(
    ("hex_bytes", "why"),
    [
        ("1805", "shortest"),  # 5 in a one-byte argument
        ("fb3ff8000000000000", "shortest exact precision"),  # 1.5 as a double
        ("fa3fc00000", "shortest exact precision"),  # 1.5 as a single
        ("a2616201616102", "increasing"),  # {"b": 1, "a": 2}
        ("a2616101616102", "increasing"),  # a repeated key
        ("9f01ff", "indefinite"),  # an indefinite-length array
        ("0102", "trailing"),
        ("f97e00", "NaN"),
    ],
)
def test_anything_but_the_deterministic_form_is_refused(hex_bytes: str, why: str) -> None:
    with pytest.raises(CborError, match=why):
        loads(bytes.fromhex(hex_bytes))


def test_nan_cannot_be_written() -> None:
    with pytest.raises(CborError):
        dumps(math.nan)
    with pytest.raises(SchemaError, match="NaN"):
        Model().const(math.nan)


# ---------------------------------------------------------------------- the model file -------


def test_a_model_file_opens_with_the_self_describe_tag() -> None:
    assert network_flow().to_bytes()[:3] == b"\xd9\xd9\xf7"


def test_the_fingerprint_is_the_sha256_of_the_body() -> None:
    model = network_flow()
    header = loads(model.to_bytes())
    assert isinstance(header, Tagged) and header.tag == SELF_DESCRIBE
    body = cast("dict[str, object]", header.value)["body"]
    assert isinstance(body, bytes)
    assert model.fingerprint() == hashlib.sha256(body).hexdigest()


def test_alpha_equivalent_models_write_byte_identical_files() -> None:
    # The acceptance property, over the same 25 randomised builds the fingerprint test uses:
    # binder allocation order and unreachable decoys shift the arena, never a byte of the file.
    files = {_build(seed).to_bytes() for seed in range(25)}
    assert len(files) == 1


def test_a_file_decodes_to_a_model_that_writes_the_same_file() -> None:
    model = network_flow()
    again = Model.from_bytes(model.to_bytes())
    assert again.to_bytes() == model.to_bytes()
    assert again.fingerprint() == model.fingerprint()
    assert again.bind(network_flow_data()).flat == model.bind(network_flow_data()).flat


def test_the_json_twin_reads_back_to_the_same_file() -> None:
    model = network_flow()
    twin = model.to_json()
    assert '"ub": {"f": "inf"}' in twin  # an infinity JSON cannot spell
    assert '"lb": 0.0' in twin  # a float keeps its point, so it never reads back as an int
    assert Model.from_json(twin).to_bytes() == model.to_bytes()


def test_save_and_load_both_forms(tmp_path: Path) -> None:
    folder = tmp_path
    model = network_flow()
    model.save(folder / "flow.efm")
    model.save(folder / "flow.efm.json")
    assert Model.load(folder / "flow.efm").to_bytes() == model.to_bytes()
    assert Model.load(folder / "flow.efm.json").to_bytes() == model.to_bytes()
    assert Model.load(folder / "flow.efm").name == "flow"


def _rewrap(body: object) -> bytes:
    raw = dumps(body)
    header = {"body": raw, "producer": "test", "fingerprint": hashlib.sha256(raw).hexdigest()}
    return dumps(Tagged(SELF_DESCRIBE, header))


#: One node record as the body spells it: ``[kind, [child ids], {attr: value}]``.
Record = list[object]


def _body(model: Model) -> tuple[str, int, list[Record], list[int]]:
    """The decoded body of ``model``'s file, as ``(format, version, nodes, roots)``."""
    header = loads(model.to_bytes())
    assert isinstance(header, Tagged)
    fields = cast("dict[str, object]", header.value)
    raw = fields["body"]
    assert isinstance(raw, bytes)
    tag, version, nodes, roots = cast("list[object]", loads(raw))
    return (
        cast("str", tag),
        cast("int", version),
        cast("list[Record]", nodes),
        cast("list[int]", roots),
    )


def test_an_altered_file_is_refused() -> None:
    data = bytearray(network_flow().to_bytes())
    data[len(data) // 2] ^= 0x01
    with pytest.raises(ArtifactError):
        Model.from_bytes(bytes(data))


def test_a_newer_format_version_is_refused() -> None:
    tag, _, nodes, roots = _body(network_flow())
    with pytest.raises(ArtifactError, match="format version"):
        Model.from_bytes(_rewrap([tag, FORMAT_VERSION + 1, nodes, roots]))


def test_a_node_table_out_of_canonical_order_is_refused() -> None:
    # min a + b over two scalars. Renumbering b's two nodes before a's keeps a valid DAG — every
    # child still precedes its parent — but it is not the canonical numbering: a second spelling
    # of the same model, which would give it a second fingerprint.
    m = Model()
    a, b = m.var("a"), m.var("b")
    m.minimize(a + b)
    tag, version, nodes, roots = _body(m)
    kinds = [record[0] for record in nodes]
    assert kinds == [
        "SetProduct",
        "VarDecl",
        "VarAccess",
        "VarDecl",
        "VarAccess",
        "Arith",
        "Objective",
    ]
    new_position = [0, 3, 4, 1, 2, 5, 6]  # old index -> new index: b's pair moves first
    renumbered: list[Record] = [[] for _ in nodes]
    for old, (kind, children, attrs) in enumerate(nodes):
        moved = [new_position[c] for c in cast("list[int]", children)]
        renumbered[new_position[old]] = [kind, moved, attrs]
    moved_roots = [new_position[r] for r in roots]
    with pytest.raises(ArtifactError, match="canonical post-order"):
        Model.from_bytes(_rewrap([tag, version, renumbered, moved_roots]))


def test_an_unknown_kind_or_attribute_is_refused() -> None:
    tag, version, nodes, roots = _body(network_flow())
    unknown_kind: Record = ["SetDifference", [], {"name": "Nodes"}]
    with pytest.raises(ArtifactError, match="unknown kind"):
        Model.from_bytes(_rewrap([tag, version, [unknown_kind, *nodes[1:]], roots]))
    unknown_attr: Record = ["SetDecl", [], {"name": "Nodes", "colour": "red"}]
    with pytest.raises(SchemaError, match="unknown attribute"):
        Model.from_bytes(_rewrap([tag, version, [unknown_attr, *nodes[1:]], roots]))


def test_a_declaration_over_a_binder_is_refused_in_a_file() -> None:
    # A hand-written file can declare x over a filter that reads the enclosing family's binder:
    # every occurrence has a binder above it, so hygiene passes, but x would mean a different set
    # at every use. The builder cannot produce it; the reader must refuse it.
    graph, roots = open_declaration()
    with pytest.raises(ArtifactError, match="depends on a binder"):
        decode_model(encode_model(graph, roots))


def test_the_model_name_travels_outside_the_file() -> None:
    assert network_flow(name="a").to_bytes() == network_flow(name="b").to_bytes()


# ---------------------------------------------------------------------- the data file --------


def test_a_data_file_round_trips_into_an_identical_bind() -> None:
    model = network_flow()
    inst = model.bind(network_flow_data())
    fingerprint, data = decode_data(inst.data_bytes())
    assert fingerprint == model.fingerprint()
    assert model.bind(data).flat == inst.flat
    twin_fingerprint, twin = decode_data_json(inst.data_json())
    assert twin_fingerprint == fingerprint
    assert model.bind(twin).flat == inst.flat


def test_a_data_file_carries_only_what_bind_used() -> None:
    data = network_flow_data()
    data["capacity"] = {}  # unused: not demanded, so not written
    _, written = decode_data(network_flow().bind(data).data_bytes())
    assert set(written) == {"Nodes", "Arcs", "cap", "cost", "balance"}


def test_a_scalar_parameter_is_keyed_by_the_empty_tuple() -> None:
    m = Model()
    cap = m.param("C")
    z = m.var("z")
    m.add(z <= cap)
    _, written = decode_data(m.bind({"C": 3}).data_bytes())
    assert written == {"C": {(): 3.0}}


def test_the_data_file_is_order_independent_for_tables() -> None:
    model = network_flow()
    data = network_flow_data()
    shuffled = dict(network_flow_data())
    items = list(cast("dict[object, float]", data["cost"]).items())
    random.Random(7).shuffle(items)
    shuffled["cost"] = dict(items)
    assert model.bind(shuffled).data_bytes() == model.bind(data).data_bytes()
