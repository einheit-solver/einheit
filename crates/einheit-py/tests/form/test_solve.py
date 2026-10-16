"""Solving on einheit, in process: every fixture's independent optimum, a flat model
solved as it stands, and the loops that carry a model einheit solves — a Dantzig-Fulkerson-Johnson
tour with its lazy subtour cuts, generated columns, and a cardinality whose rows have no bound
solved through its native indicators."""

from __future__ import annotations

import math
import random
import subprocess

import pytest

from cross_language import FIXTURES, Fixture
from einheit import solve
from einheit.form import Model, problem
from einheit.form.library import (
    Assignment,
    BestSubsetSelection,
    Cardinality,
    Circuit,
    FacilityLocation,
    Implication,
    Knapsack,
    LotSizing,
    NetworkFlow,
    SetCover,
    SetPartition,
    ShortestPath,
)
from einheit.form.solve import solve_structure
from einheit.form.structure import Structure

LIBRARY: list[type[Structure]] = [
    Knapsack,
    NetworkFlow,
    ShortestPath,
    Assignment,
    FacilityLocation,
    LotSizing,
    SetCover,
    SetPartition,
    BestSubsetSelection,
    Implication,
    Cardinality,
]


@pytest.mark.parametrize("fixture", FIXTURES, ids=[f.name for f in FIXTURES])
def test_every_fixture_solves_to_its_independent_optimum(fixture: Fixture) -> None:
    solution = solve(problem(fixture.build(), fixture.data, select=fixture.select))
    assert solution.status in ("optimal", "bound"), solution.notes
    assert solution.objective == pytest.approx(fixture.optimum, abs=1e-6)


def _relaxations(structure: type[Structure]) -> set[str]:
    template = structure.__template__
    return {
        name
        for name, node in template.formulations.items()
        if template.graph.node(node).get("relaxes") is True
    }


@pytest.mark.parametrize("structure", LIBRARY, ids=[s.__name__ for s in LIBRARY])
def test_every_formulation_reaches_the_same_optimum(structure: type[Structure]) -> None:
    rng = random.Random(1)
    sample = getattr(structure, "sample")  # noqa: B009 — every library structure offers one
    for _ in range(3):
        data = sample(rng)
        results = {
            form: solve_structure(structure, data, select=form, algorithms=False)
            for form in structure.formulations()
            if form not in _relaxations(structure)
        }
        statuses = {r.status for r in results.values()}
        assert len(statuses) == 1, {f: r.status for f, r in results.items()}
        values = [r.objective for r in results.values() if r.objective is not None]
        assert all(v == pytest.approx(values[0], abs=1e-6) for v in values), values


def test_infeasible_and_unbounded_are_told_apart() -> None:
    m = Model()
    x = m.var("x", ub=1.0)
    m.add(x >= 2)
    m.minimize(x)
    assert solve(problem(m, {})).status == "infeasible"
    free = Model()
    y = free.var("y", lb=-math.inf)
    free.minimize(y)
    assert solve(problem(free, {})).status == "unbounded"


def test_a_flat_model_solves_as_it_stands_and_relaxed() -> None:
    m = Model()
    x = m.var("x", ub=10.0, vtype="int")
    m.add(3 * x >= 1)
    m.minimize(x)
    flat = m.bind({}).flat
    assert flat.solve().objective == pytest.approx(1.0)
    assert flat.solve(relax=True).objective == pytest.approx(1 / 3)


def _ring() -> dict[str, object]:
    nodes = [f"r{i}" for i in range(8)]
    arcs = [(u, v) for u in nodes for v in nodes if u != v]
    rng = random.Random(8)
    return {
        "tour.nodes": nodes,
        "tour.arcs": arcs,
        "tour.length": {a: rng.randint(1, 20) for a in arcs},
        "tour.start": [nodes[0]],
    }


def test_a_dfj_tour_solves_with_its_lazy_cuts() -> None:
    m = Model()
    tour = m.add(Circuit(), name="tour")
    m.minimize(tour.total)
    data = _ring()
    dfj = solve(problem(m, data))
    mtz = solve(problem(m, data, select={"tour": "mtz"}))
    assert dfj.realization == {"tour": "dfj"}  # eight nodes: DFJ is preferred
    assert dfj.cuts > 0
    assert dfj.status == mtz.status == "optimal"
    assert dfj.objective == pytest.approx(mtz.objective)


def test_generated_columns_reach_the_arc_formulations_optimum() -> None:
    data = NetworkFlow.sample(random.Random(6))
    paths = solve_structure(NetworkFlow, data, select="path_based")
    arcs = solve_structure(NetworkFlow, data, select="arc_based")
    assert paths.status == arcs.status == "optimal"
    assert paths.objective == pytest.approx(arcs.objective)


def test_a_cardinality_with_no_bound_solves_natively() -> None:
    m = Model()
    items = m.set("I")
    v = m.var("v", index=items, lb=-10.0)
    w = m.param("w", index=items)
    m.add(Cardinality(items=items, k=2, x=v), name="card")
    m.add(m.forall(items, lambda i: v[i] <= w[i]), name="cap")
    m.maximize(m.sum(items, lambda i: v[i]))
    data = {"I": ["a", "b", "c", "d"], "w": {"a": 3, "b": 5, "c": 4, "d": 1}}
    solution = solve(problem(m, data))
    assert (solution.status, solution.realization) == ("optimal", {"card": "native"})
    assert solution.objective == pytest.approx(9.0)


def test_einheit_solves_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    # No subprocess: a solve that started one would raise here.
    def no_process(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a solve started a process")

    monkeypatch.setattr(subprocess, "Popen", no_process)
    m = Model()
    k = m.add(Knapsack(), name="k")
    m.maximize(k.total)
    data = {f"k.{key}": v for key, v in Knapsack.sample(random.Random(2)).items()}
    assert solve(problem(m, data)).status == "optimal"


def test_a_time_limit_too_short_for_a_proof_is_the_status() -> None:
    # A stop short of a proof is reported as the limit, with the reason, never as an incumbent.
    m = Model()
    tour = m.add(Circuit(), name="tour")
    m.minimize(tour.total)
    solution = solve(problem(m, _ring(), select={"tour": "mtz"}), time_limit=1e-9)
    assert solution.status == "time_limit"
    assert solution.objective is None
    assert not solution.values
    assert any("without a proof" in note for note in solution.notes)
