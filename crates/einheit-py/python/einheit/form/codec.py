"""The einheit_form artifact — the model file, its JSON twin, and the data file (§8).

The encoders and the model file's decoder are the Rust core's (``einheit.form._core``, the
architecture page ``ir``); this module is how a Python caller reaches them.

**The artifact is the DAG, never Python** (R6). A model file holds the closed-kind node table and
the statement roots and nothing else: no callable, no pickle, no source, no instance data.

Model file (``.efm``) — CBOR, deterministically encoded (:mod:`einheit.form.cbor`)::

    55799({                                  ; self-describe tag: the bytes d9 d9 f7 open a file
      "body":        bytes,                  ; the canonical encoding of the body, below
      "producer":    "einheit_form 0.1.0",
      "fingerprint": "<sha-256 of body, hex>",
    })

    body = ["einheit_form", FORMAT_VERSION, nodes, roots]
    nodes = [[kind, [child ids...], {attr: value}], ...]     ; ids are positions in `nodes`
    roots = [id, ...]                                        ; statements in model order

The node table is the sub-DAG under the roots in **canonical order**: the deterministic post-order
walk of :meth:`Graph.reachable`, so children precede parents, nothing unreachable is present, and
the order depends on the model's shape alone. Together with de Bruijn binders and
deterministic CBOR, that makes alpha-equivalent models byte-identical — the file, not just a hash of
it — and the **fingerprint** is the SHA-256 of the body bytes. The header carries the fingerprint so
a reader can check it, and the producer for provenance; neither is part of what is hashed. A model's
display name is not in the file at all: it is not part of the model.

The decoder accepts **only** the canonical file: deterministic CBOR, the current format version,
every node within its kind's schema, children before parents, the table in exactly the canonical
order with no duplicate node, no open binder, and a fingerprint that matches. Anything else is two
spellings of one model, which would make the fingerprint meaningless.

**JSON twin** (``.efm.json``) — the same header and body, for a human to read and diff: one node
per line; an attribute float is written with a decimal point or exponent so it never reads back as
an integer, and an infinite one as ``{"f": "inf"}`` / ``{"f": "-inf"}``, which JSON cannot spell.
It decodes to the same model and re-encodes to the same bytes.

Data file (``.efd``) — the normalized data a clean bind used, self-describing without the model::

    55799(["einheit_form/data", 1, "<model fingerprint>", {
        "<set name>":   {"set": [element, ...]},             ; in data order — order is meaning
        "<param name>": {"param": {key: value, ...}},        ; a scalar's key is []
    }])
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import cast

from einheit.form import _core
from einheit.form.cbor import SELF_DESCRIBE, CborError, Tagged, dumps, loads
from einheit.form.data import Elem
from einheit.form.errors import SchemaError
from einheit.form.graph import Graph
from einheit.form.node import NodeId
from einheit.form.version import __version__

__all__ = [
    "BODY_TAG",
    "DATA_TAG",
    "DATA_VERSION",
    "ArtifactError",
    "decode_data",
    "decode_data_json",
    "decode_model",
    "decode_model_json",
    "encode_body",
    "encode_data",
    "encode_data_json",
    "encode_model",
    "encode_model_json",
    "fingerprint",
]

BODY_TAG = "einheit_form"
DATA_TAG = "einheit_form/data"
DATA_VERSION = 1

#: Every leaf's supplied data after normalization: a set's members, or a parameter's table.
LeafData = Mapping[str, "tuple[Elem, ...] | Mapping[Elem, float]"]


class ArtifactError(SchemaError):
    """A file that is not a canonical einheit_form artifact of this format version."""


def _untag(value: object) -> object:
    if not isinstance(value, Tagged) or value.tag != SELF_DESCRIBE:
        raise ArtifactError("a file opens with the self-describe tag 55799")
    return value.value


# ---------------------------------------------------------------------- the model -----------


def encode_body(graph: Graph, roots: Sequence[NodeId]) -> bytes:
    """The canonical bytes of the sub-DAG under ``roots`` — what the fingerprint hashes."""
    return graph._encode_body(roots)  # pyright: ignore[reportPrivateUsage]


def fingerprint(graph: Graph, roots: Sequence[NodeId]) -> str:
    """SHA-256 (hex) of the canonical body — identical for alpha-equivalent models."""
    return graph.fingerprint(roots)


def _producer() -> str:
    return f"einheit_form {__version__}"


def encode_model(graph: Graph, roots: Sequence[NodeId]) -> bytes:
    """The model file: header + canonical body."""
    return graph._encode_model(roots, _producer())  # pyright: ignore[reportPrivateUsage]


def decode_model(data: bytes) -> tuple[Graph, tuple[NodeId, ...]]:
    """Read a model file; raise :class:`ArtifactError` unless it is canonical and intact."""
    graph = Graph()
    roots = graph._load(data)  # pyright: ignore[reportPrivateUsage]
    return graph, cast("tuple[NodeId, ...]", tuple(roots))


# ---------------------------------------------------------------------- the JSON twin --------


def encode_model_json(graph: Graph, roots: Sequence[NodeId]) -> str:
    """The JSON twin of the model file — the same header and body, one node per line."""
    return graph._model_json(roots, _producer())  # pyright: ignore[reportPrivateUsage]


def decode_model_json(text: str) -> tuple[Graph, tuple[NodeId, ...]]:
    """Read a JSON twin back into the model it spells."""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"not JSON: {exc}") from exc
    if not isinstance(document, dict) or "body" not in document:
        raise ArtifactError("the JSON twin is an object with a body")
    header = cast("dict[str, object]", document)
    try:
        body = dumps(_from_json(header["body"]))
    except CborError as exc:
        raise ArtifactError(f"the body is outside the artifact's vocabulary: {exc}") from exc
    digest = hashlib.sha256(body).hexdigest()
    if header.get("fingerprint") != digest:
        raise ArtifactError("the fingerprint does not match the body — the file was altered")
    producer = header.get("producer")
    file = dumps(
        Tagged(
            SELF_DESCRIBE,
            {
                "body": body,
                "producer": producer if isinstance(producer, str) else "",
                "fingerprint": digest,
            },
        )
    )
    return decode_model(file)


def _from_json(value: object) -> object:
    """Undo the twin's spellings: ``{"f": "inf"}`` back to a float, recursively."""
    if isinstance(value, dict):
        mapping = cast("dict[str, object]", value)
        if set(mapping) == {"f"} and mapping["f"] in ("inf", "-inf"):
            return math.inf if mapping["f"] == "inf" else -math.inf
        return {k: _from_json(v) for k, v in mapping.items()}
    if isinstance(value, list):
        return [_from_json(v) for v in cast("list[object]", value)]
    return value


# ---------------------------------------------------------------------- the data --------------


def encode_data(
    model_fingerprint: str,
    sets: Mapping[str, tuple[Elem, ...]],
    params: Mapping[str, Mapping[Elem, float]],
) -> bytes:
    """The data file for a bind of the model with ``model_fingerprint``."""
    return _core.encode_data(model_fingerprint, sets, params)


def decode_data(data: bytes) -> tuple[str, dict[str, object]]:
    """Read a data file: the fingerprint of the model it was bound for, and data ``bind`` takes."""
    try:
        outer = loads(data)
    except CborError as exc:
        raise ArtifactError(f"not a canonical CBOR file: {exc}") from exc
    body = _untag(outer)
    return _data_from_body(body)


def encode_data_json(
    model_fingerprint: str,
    sets: Mapping[str, tuple[Elem, ...]],
    params: Mapping[str, Mapping[Elem, float]],
) -> str:
    """The JSON twin of the data file. A parameter becomes ``[key, value]`` pairs, in the
    canonical key order, since a JSON object cannot be keyed by an array."""
    return _core.data_json(model_fingerprint, sets, params)


def decode_data_json(text: str) -> tuple[str, dict[str, object]]:
    """Read a data twin back into the data it spells."""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"not JSON: {exc}") from exc
    if not isinstance(document, list) or len(cast("list[object]", document)) != 4:
        raise ArtifactError("the data twin is [format, version, model, entries]")
    tag, version, model, entries = cast("list[object]", document)
    if not isinstance(entries, dict):
        raise ArtifactError("the data entries must be an object")
    rebuilt: dict[str, object] = {}
    for name, entry in cast("dict[str, object]", entries).items():
        if isinstance(entry, dict) and "param" in entry:
            pairs = cast("list[list[object]]", cast("dict[str, object]", entry)["param"])
            table: dict[object, object] = {}
            for key, value in pairs:
                table[_hashable(key)] = _from_json(value)
            rebuilt[name] = {"param": table}
        else:
            rebuilt[name] = entry
    return _data_from_body([tag, version, model, rebuilt])


def _data_from_body(body: object) -> tuple[str, dict[str, object]]:
    if not isinstance(body, list) or len(cast("list[object]", body)) != 4:
        raise ArtifactError("a data file is [format, version, model, entries]")
    tag, version, model, entries = cast("list[object]", body)
    if tag != DATA_TAG or version != DATA_VERSION:
        raise ArtifactError(f"not an einheit_form data file of version {DATA_VERSION}")
    if not isinstance(model, str) or not isinstance(entries, dict):
        raise ArtifactError("a data file names its model and maps names to entries")
    data: dict[str, object] = {}
    for name, entry in cast("dict[object, object]", entries).items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ArtifactError(f"data entry {name!r} is not {{'set': ...}} or {{'param': ...}}")
        shape = cast("dict[object, object]", entry)
        if set(shape) == {"set"} and isinstance(shape["set"], list):
            data[name] = shape["set"]
        elif set(shape) == {"param"} and isinstance(shape["param"], dict):
            data[name] = shape["param"]
        else:
            raise ArtifactError(f"data entry {name!r} is not {{'set': ...}} or {{'param': ...}}")
    return model, data


def _hashable(value: object) -> object:
    if isinstance(value, list):
        return tuple(_hashable(v) for v in cast("list[object]", value))
    return value
