"""The projection-contract harness (§7.3): it passes the library and catches broken structures.

A harness that never fails proves nothing, so every "the projections agree" test here stands
beside a structure the harness must refuse — one formulation deliberately encoding a different
set — and the refusal is asserted by what it names.
"""

from __future__ import annotations

import math
import random

import pytest

from einheit.form import Model
from einheit.form.library import (
    Abs,
    Cardinality,
    Implication,
    IndexedImplication,
    PiecewiseLinear,
)
from einheit.form.structure import Formulation, Input, Port, Structure, formulation
from einheit.form.verify import verify_realizations

LIBRARY: tuple[type[Structure], ...] = (
    Abs,
    PiecewiseLinear,
    Implication,
    IndexedImplication,
    Cardinality,
)


@pytest.mark.parametrize("structure", LIBRARY, ids=[s.__name__ for s in LIBRARY])
def test_every_library_structure_keeps_its_projection_contract(
    structure: type[Structure],
) -> None:
    sample = getattr(structure, "sample")  # noqa: B009 — every library structure offers one
    report = verify_realizations(structure, sample, samples=12, directions=6, seed=7)
    assert report.ok, report.summary()
    # A structure with one formulation has nothing to reach across; it still solves.
    assert report.solves > 0 and (report.reaches > 0 or len(structure.formulations()) == 1)


@pytest.mark.parametrize("structure", LIBRARY, ids=[s.__name__ for s in LIBRARY])
def test_every_formulation_is_a_solvable_fallback(structure: type[Structure]) -> None:
    # R5: whatever else a structure offers, each formulation alone yields a model einheit
    # solves — a native one bound for it, since it enforces indicators.
    sample = getattr(structure, "sample")  # noqa: B009
    drawn = sample(random.Random(3))
    for name in structure.formulations():
        m = Model()
        m.add(structure(), name="s")
        data = {f"s.{k}": v for k, v in drawn.items()}
        flat = m.bind(data, select={"s": name}, enforces=("indicator",)).flat
        assert flat.solve().status == "optimal", name


class OneSidedAbs(Structure):
    """A broken Abs: its second formulation forgets ``value >= -x``."""

    x = Port.scalar(lb=-math.inf)
    value = Port.cost()

    @formulation(default=True)
    def epigraph(self, f: Formulation) -> None:
        f.charge(self.value, self.x, name="above")
        f.charge(self.value, -self.x, name="below")

    @formulation
    def one_sided(self, f: Formulation) -> None:
        f.charge(self.value, self.x)


def test_a_formulation_encoding_a_larger_set_is_caught() -> None:
    report = verify_realizations(OneSidedAbs, lambda rng: {}, samples=2, directions=8, seed=1)
    assert not report.ok
    assert any("one_sided" in m.what for m in report.mismatches)


class HullOnly(Structure):
    """A broken piecewise-linear function: convex weights with no adjacency, i.e. the convex hull
    of the breakpoints instead of the graph of the function."""

    points = Input.set()
    segments = Input.subset(lo="points", hi="points")
    at = Input.param("points")
    height = Input.param("points")
    x = Port.scalar(lb=-math.inf)
    y = Port.scalar(lb=-math.inf)

    @formulation(default=True)
    def exact(self, f: Formulation) -> None:
        weight = f.var("weight", index=self.points)
        pick = f.var("pick", index=self.segments, vtype="bin")
        p, s = self.points.element(), self.segments.element()
        f.add(f.sum(s, pick[s]) == 1, name="one_segment")
        f.add(f.sum(p, weight[p]) == 1, name="convexity")
        f.add(self.x == f.sum(p, self.at[p] * weight[p]), name="x")
        f.add(self.y == f.sum(p, self.height[p] * weight[p]), name="y")
        q, left, right = self.points.element(), self.segments.element(), self.segments.element()
        starts = f.sum(left, pick[left], over=self.segments.where(left, left.lo == q))
        ends = f.sum(right, pick[right], over=self.segments.where(right, right.hi == q))
        f.add(f.forall(q, weight[q] <= starts + ends, name="adjacent"))

    @formulation
    def hull(self, f: Formulation) -> None:
        weight = f.var("weight", index=self.points)
        p, q, r = self.points.element(), self.points.element(), self.points.element()
        f.add(f.sum(p, weight[p]) == 1, name="convexity")
        f.add(self.x == f.sum(q, self.at[q] * weight[q]), name="x")
        f.add(self.y == f.sum(r, self.height[r] * weight[r]), name="y")


def test_a_relaxed_formulation_is_caught() -> None:
    def zigzag(rng: random.Random) -> dict[str, object]:
        del rng  # a non-convex function, so its hull strictly contains its graph
        return {
            "points": ["a", "b", "c"],
            "segments": [("a", "b"), ("b", "c")],
            "at": {"a": 0, "b": 1, "c": 2},
            "height": {"a": 0, "b": 4, "c": 0},
        }

    report = verify_realizations(HullOnly, zigzag, samples=1, directions=12, slices=12, seed=2)
    assert not report.ok
    assert any("hull" in m.what for m in report.mismatches)
