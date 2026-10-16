"""Relaxation-typed realizations: a formulation declared as a bound, not an encoding.

A declared relaxation's projection contains the structure's. Selection never picks one unasked, a
solve through one reports a ``bound``, and the harness checks containment: never a worse optimum
than the exact formulations, and every exact point reachable. Each check stands beside a case it
must refuse.
"""

from __future__ import annotations

import random

import pytest

from cross_language import Hedge
from einheit import solve
from einheit.form import DataGapError, Model, SchemaError
from einheit.form.library import Circuit
from einheit.form.solve import solve_structure
from einheit.form.structure import Formulation, Input, Port, Structure, card, formulation
from einheit.form.verify import verify_realizations


def test_circuits_assignment_relaxation_is_checked_as_a_bound() -> None:
    report = verify_realizations(Circuit, Circuit.sample, samples=4, directions=4, slices=4, seed=3)
    assert report.ok, report.summary()
    assert report.bounds > 0


class AssignmentAsExact(Circuit):
    """The assignment formulation declared exact: its optimum may be a set of subtours."""

    @formulation
    def assignment(self, f: Formulation) -> None:
        n, m = self.nodes.element(), self.nodes.element()
        a, b, c = self.arcs.element(), self.arcs.element(), self.arcs.element()
        leave = f.sum(a, self.use[a], over=self.arcs.where(a, a.tail == n))
        enter = f.sum(b, self.use[b], over=self.arcs.where(b, b.head == m))
        f.add(f.forall(n, leave == 1, name="leave"))
        f.add(f.forall(m, enter == 1, name="enter"))
        f.charge(self.total, f.sum(c, self.length[c] * self.use[c]))


def _four_nodes(rng: random.Random) -> dict[str, object]:
    nodes = [f"n{i}" for i in range(4)]
    arcs = [(u, v) for u in nodes for v in nodes if u != v]
    return {
        "nodes": nodes,
        "arcs": arcs,
        "length": {a: rng.randint(1, 9) for a in arcs},
        "start": [nodes[0]],
    }


def test_the_same_formulation_declared_exact_is_refused() -> None:
    report = verify_realizations(AssignmentAsExact, _four_nodes, samples=3, directions=6, seed=1)
    assert not report.ok


class Capped(Structure):
    """``x ≤ 4``, with one declared relaxation that is one and one that is not."""

    x = Port.scalar(lb=-5.0, ub=5.0)

    @formulation(default=True)
    def exact(self, f: Formulation) -> None:
        f.add(self.x <= 4, name="cap")

    @formulation(relaxes=True)
    def loose(self, f: Formulation) -> None:
        f.add(self.x <= 5, name="cap")


class Overclaimed(Capped):
    """A "relaxation" that cuts off part of the structure: ``x ≤ 3``."""

    @formulation(relaxes=True)
    def loose(self, f: Formulation) -> None:
        f.add(self.x <= 3, name="cap")


def test_a_relaxation_must_contain_the_structure() -> None:
    kept = verify_realizations(Capped, lambda rng: {}, samples=1, directions=12, seed=2)
    assert kept.ok, kept.summary()
    assert kept.bounds > 0
    refused = verify_realizations(Overclaimed, lambda rng: {}, samples=1, directions=12, seed=2)
    assert not refused.ok
    assert any("never do worse" in m.what or "cannot reach" in m.what for m in refused.mismatches)


def test_selection_never_picks_a_relaxation_unasked() -> None:
    m = Model()
    h = m.add(Hedge(), name="h")
    m.maximize(h.x)
    (pick,) = m.bind({}).picks
    assert (pick.formulation, pick.reason, pick.relaxes) == ("doubled", "available", False)
    assert solve(m.problem({})).objective == pytest.approx(4.0)


class OnlyTheBoundRuns(Structure):
    """With ``limit`` absent, the only formulation that could run is a relaxation."""

    x = Port.scalar(ub=20.0)
    limit = Input.scalar(optional=True)

    @formulation(default=True)
    def given(self, f: Formulation) -> None:
        f.add(self.x <= self.limit, name="given")

    @formulation(relaxes=True)
    def loose(self, f: Formulation) -> None:
        f.add(self.x <= 10, name="loose")


def test_a_relaxation_never_stands_in_for_an_unrealizable_structure() -> None:
    m = Model()
    o = m.add(OnlyTheBoundRuns(), name="o")
    m.maximize(o.x)
    report = m.check_data({})
    assert not report.ok
    assert "o.limit" in report.summary() and "loose" not in report.summary()
    with pytest.raises(DataGapError):
        m.bind({})


def test_an_explicit_relaxation_solves_to_a_bound() -> None:
    m = Model()
    h = m.add(Hedge(), name="h")
    m.maximize(h.x)
    result = solve(m.problem({}, select={"h": "loose"}))
    assert result.status == "bound"
    assert result.objective == pytest.approx(10.0)
    assert [p.relaxes for p in result.picks] == [True]
    assert any("bound" in note for note in result.notes)


def test_a_relaxed_tour_bounds_the_tour_from_below() -> None:
    rng = random.Random(6)
    for _ in range(4):
        data = _four_nodes(rng)
        tour = solve_structure(Circuit, data, algorithms=False)
        bound = solve_structure(Circuit, data, select="assignment")
        assert tour.status == "optimal" and bound.status == "bound"
        assert bound.objective is not None and tour.objective is not None
        assert bound.objective <= tour.objective


def test_a_relaxation_is_never_the_default_nor_preferred() -> None:
    with pytest.raises(SchemaError, match="exact"):

        class BoundDefault(Structure):  # pyright: ignore[reportUnusedClass]
            x = Port.scalar(ub=1.0)

            @formulation(default=True, relaxes=True)
            def only(self, f: Formulation) -> None:
                f.add(self.x <= 1, name="cap")

            @formulation
            def other(self, f: Formulation) -> None:
                f.add(self.x <= 1, name="cap")

    with pytest.raises(SchemaError, match="when="):

        class PreferredBound(Structure):  # pyright: ignore[reportUnusedClass]
            items = Input.set()
            x = Port.scalar(ub=1.0)

            @formulation(default=True)
            def exact(self, f: Formulation) -> None:
                f.add(self.x <= 1, name="cap")

            @formulation(relaxes=True, when=lambda s: card(s.items) >= 1)
            def loose(self, f: Formulation) -> None:
                f.add(self.x <= 2, name="cap")

    with pytest.raises(SchemaError, match="only relaxations"):

        class NothingExact(Structure):  # pyright: ignore[reportUnusedClass]
            x = Port.scalar(ub=1.0)

            @formulation(relaxes=True)
            def loose(self, f: Formulation) -> None:
                f.add(self.x <= 2, name="cap")
