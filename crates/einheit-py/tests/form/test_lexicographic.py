"""Objectives at several priorities: lexicographic levels, weighted sums within a level.

The model: two integer columns sharing a capacity of 10. Maximizing ``x`` at a higher priority
than ``y`` gives ``(10, 0)``; the same two objectives weighted 1 and 2 at one priority give
``(0, 10)``, so the two shapes are told apart by the point they return.
"""

from __future__ import annotations

import pytest

from einheit import solve
from einheit.form import Model, problem
from einheit.form.errors import TypeMismatchError
from einheit.form.kinds import NodeKind

DATA = {"C": 10}


def _model(*, lexicographic: bool) -> Model:
    m = Model("lexicographic")
    capacity = m.param("C")
    x = m.var("x", vtype="int", lb=0, ub=10)
    y = m.var("y", vtype="int", lb=0, ub=10)
    m.add(x + y <= capacity, name="capacity")
    if lexicographic:
        m.maximize(x, priority=2)
        m.maximize(y, priority=1)
    else:
        m.maximize(x, priority=1, weight=1.0)
        m.maximize(y, priority=1, weight=2.0)
    return m


def test_a_two_level_objective_round_trips_through_the_file() -> None:
    m = _model(lexicographic=True)
    back = Model.from_bytes(m.to_bytes())
    assert back.fingerprint() == m.fingerprint()
    assert back.to_bytes() == m.to_bytes()
    objectives = [r for r in back.roots if back.graph.node(r).kind is NodeKind.OBJECTIVE]
    assert [back.graph.node(r).get("priority") for r in objectives] == [2, 1]


def test_bind_states_the_lower_level_beside_the_first() -> None:
    flat = _model(lexicographic=True).bind(DATA).flat
    assert flat.sense == "max"
    assert len(flat.secondary) == 1
    level = flat.secondary[0]
    assert (level.priority, level.sense) == (1, "max")
    assert flat.objective == ((flat.column("x"), 1.0),)
    assert level.objective == ((flat.column("y"), 1.0),)


def test_the_lexicographic_optimum_is_not_the_weighted_one() -> None:
    lexicographic = solve(problem(_model(lexicographic=True), DATA))
    assert lexicographic.status == "optimal", lexicographic.notes
    assert lexicographic.values["x"] == pytest.approx(10.0)
    assert lexicographic.values["y"] == pytest.approx(0.0)
    assert lexicographic.objectives == pytest.approx((10.0, 0.0))
    assert lexicographic.objective == pytest.approx(10.0)

    weighted = solve(problem(_model(lexicographic=False), DATA))
    assert weighted.status == "optimal", weighted.notes
    assert weighted.values["x"] == pytest.approx(0.0)
    assert weighted.values["y"] == pytest.approx(10.0)
    assert weighted.objective == pytest.approx(20.0)
    assert weighted.objectives == ()


def test_objectives_of_both_senses_at_one_priority_take_the_first_ones_sense() -> None:
    m = Model("mixed")
    x = m.var("x", vtype="int", lb=0, ub=10)
    y = m.var("y", vtype="int", lb=0, ub=10)
    m.add(x + y <= 10, name="capacity")
    m.maximize(x, priority=0)
    m.minimize(y, priority=0, weight=3.0)
    flat = m.bind({}).flat
    assert flat.sense == "max"
    assert dict(flat.objective) == {flat.column("x"): 1.0, flat.column("y"): -3.0}


def test_minimize_without_a_priority_replaces_every_objective() -> None:
    m = _model(lexicographic=True)
    m.minimize(m.var("z", lb=0, ub=1))
    objectives = [r for r in m.roots if m.graph.node(r).kind is NodeKind.OBJECTIVE]
    assert len(objectives) == 1
    assert m.graph.node(objectives[0]).get("priority") is None


def test_a_weight_needs_a_priority() -> None:
    m = Model("weight")
    x = m.var("x", lb=0, ub=1)
    with pytest.raises(TypeMismatchError, match="weight needs a priority"):
        m.minimize(x, weight=2.0)
