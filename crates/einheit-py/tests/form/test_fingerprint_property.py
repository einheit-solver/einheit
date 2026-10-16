"""The property M3 rests on: alpha-equivalence ⇒ identical fingerprint.

Two freedoms must be invisible to the hash, and both are exercised here by construction rather than
by one hand-written pair:

* **binder identity** — which uid a symbol happened to get, which shifts whenever an unrelated
  symbol is minted first;
* **unreachable nodes** — declarations and throwaway symbols that exist in the arena but are not
  reachable from a statement root.

If either leaked in, the canonical file could not be byte-identical across producers and the
fingerprint would be useless for caching flattening/presolve results.
"""

from __future__ import annotations

import random

from einheit.form import Model


def _build(seed: int) -> Model:
    """Build the *same* model every time, minting binder symbols at random points."""
    rng = random.Random(seed)
    m = Model()
    left = m.set("Left")
    right = m.set("Right")
    pairs = m.productset(a=left, b=right)
    arcs = m.subset(pairs, "Arcs")
    weight = m.param("w", index=arcs)
    x = m.var("x", index=arcs)

    for _ in range(rng.randrange(4)):
        _ = arcs.element()  # decoys: shift every later uid, and stay unreachable
    outer = left.element()
    for _ in range(rng.randrange(4)):
        _ = right.element()
    inner = arcs.element()

    total = m.sum(inner, weight[inner] * x[inner], over=arcs.where(inner, inner.a == outer))
    _ = m.add(m.forall(outer, total <= 1))
    _ = m.minimize(m.sum(inner, x[inner]))

    if rng.random() < 0.5:
        _ = m.set("never used")  # an unreachable declaration must not move the hash
    return m


def test_binder_identity_and_unreachable_nodes_are_invisible() -> None:
    prints = {_build(seed).fingerprint() for seed in range(25)}
    assert len(prints) == 1


def test_the_arena_really_did_differ_between_builds() -> None:
    # Guards the test above against being vacuous: if every build produced an identical arena, the
    # shared fingerprint would prove nothing about alpha-equivalence.
    sizes = {len(_build(seed).graph) for seed in range(25)}
    assert len(sizes) > 1


def test_alpha_equivalent_models_flatten_identically() -> None:
    # Bind reads the canonical DAG and nothing else: binder uids and unreachable decoys shift the
    # arena, never a column, a row, or a coefficient.
    data = {
        "Left": ["p", "q"],
        "Right": [1, 2],
        "Arcs": [("p", 1), ("q", 1), ("q", 2)],
        "w": {("p", 1): 2.0, ("q", 1): 3.0, ("q", 2): 5.0},
    }
    flats = {_build(seed).bind(data).flat for seed in range(25)}
    assert len(flats) == 1
