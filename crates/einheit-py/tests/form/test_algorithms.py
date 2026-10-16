"""The registry, its built-in algorithms, and graceful degradation.

Acceptance: an unresolvable ``AlgorithmRef`` still yields a solvable model through the MIP
fallback. The algorithms and the loops run in the core; an oracle answer is checked against the
default formulation there, and the core's own tests pin that boundary with oracles that lie on
purpose (``crates/einheit-form/tests/loops.rs``), and the algorithms against brute force
(``algorithms::builtin::tests``).
"""

from __future__ import annotations

import math
import random
from typing import cast

import pytest

from einheit import solve
from einheit.form import Model, problem
from einheit.form.library import (
    Assignment,
    Circuit,
    Knapsack,
    LotSizing,
    NetworkFlow,
    ShortestPath,
)
from einheit.form.registry import algorithms
from einheit.form.solve import solve_structure
from einheit.form.structure import Algorithm, Formulation, Input, Port, Structure, formulation
from einheit.form.verify import verify_realizations

ORACLES: dict[type[Structure], str] = {
    Knapsack: "einheit.knapsack_dp",
    ShortestPath: "einheit.dijkstra",
    Assignment: "einheit.hungarian",
    NetworkFlow: "einheit.successive_shortest_paths",
    LotSizing: "einheit.wagner_whitin",
}


def test_the_registry_holds_einheits_own_algorithms() -> None:
    kinds = {a.id: a.kind for a in algorithms()}
    assert all(id.startswith("einheit.") for id in kinds)
    assert kinds["einheit.knapsack_dp"] == "oracle"
    assert kinds["einheit.knapsack_cover"] == "separator"
    assert kinds["einheit.subtour_elimination"] == "separator"
    assert kinds["einheit.flow_paths"] == "pricer"
    assert len(kinds) == 9


@pytest.mark.parametrize("structure", list(ORACLES), ids=[s.__name__ for s in ORACLES])
def test_every_builtin_oracle_agrees_with_the_mip(structure: type[Structure]) -> None:
    sample = getattr(structure, "sample")  # noqa: B009 — every library structure offers one
    rng = random.Random(4)
    for _ in range(6):
        data = sample(rng)
        fast = solve_structure(structure, data)
        exact = solve_structure(structure, data, algorithms=False)
        assert fast.realization == {"s": ORACLES[structure]}, fast.notes
        assert fast.status == exact.status == "optimal"
        assert fast.objective == pytest.approx(exact.objective)


def test_an_oracle_honours_port_bounds() -> None:
    data = {
        "items": ["a", "b", "c"],
        "value": {"a": 10, "b": 7, "c": 6},
        "weight": {"a": 5, "b": 3, "c": 3},
        "capacity": 6,
    }
    free = solve_structure(Knapsack, data)
    banned = solve_structure(Knapsack, data, ports={"pick": {"b": (0.0, 0.0)}})
    assert free.objective == pytest.approx(13.0)  # b + c
    assert banned.objective == pytest.approx(10.0)  # a alone
    assert banned.realization == {"s": "einheit.knapsack_dp"}


def test_an_oracle_that_cannot_honour_a_bound_hands_over_to_the_mip() -> None:
    data = ShortestPath.sample(random.Random(1))
    first_arc = data["arcs"][0]  # pyright: ignore[reportIndexIssue, reportUnknownVariableType]
    forced = solve_structure(ShortestPath, data, ports={"use": {first_arc: (1.0, 1.0)}})
    assert forced.realization == {"s": "flow"}
    assert any("einheit.dijkstra answered inapplicable" in n for n in forced.notes)


def test_an_inapplicable_algorithm_is_skipped_by_its_predicate() -> None:
    data = ShortestPath.sample(random.Random(2))
    lengths = dict(cast("dict[object, int]", data["length"]))
    lengths[next(iter(lengths))] = -1
    data["length"] = lengths
    result = solve_structure(ShortestPath, data)
    assert result.realization == {"s": "flow"}
    assert any("does not apply" in n for n in result.notes)


class Imported(Structure):
    """A structure naming an algorithm from a namespace phase 1 does not resolve."""

    items = Input.set()
    weight = Input.param("items")
    x = Port.var("items", ub=1.0, vtype="bin")
    total = Port.cost("max")
    fast = Algorithm("acme.solver_x")

    @formulation(default=True)
    def mip(self, f: Formulation) -> None:
        i, j = self.items.element(), self.items.element()
        f.add(f.sum(i, self.x[i]) <= 2, name="two")
        f.charge(self.total, f.sum(j, self.weight[j] * self.x[j]))


def test_an_unresolvable_algorithm_degrades_to_the_mip_fallback() -> None:
    data = {"items": ["a", "b", "c"], "weight": {"a": 4, "b": 9, "c": 1}}
    result = solve_structure(Imported, data)
    assert (result.status, result.realization) == ("optimal", {"s": "mip"})
    assert result.objective == pytest.approx(13.0)
    assert any("acme.solver_x is not available here" in n for n in result.notes)
    # The reference is in the artifact, so every consumer still holds the whole structure.
    m = Model()
    m.add(Imported(), name="s")
    again = Model.from_bytes(m.to_bytes())
    assert again.to_bytes() == m.to_bytes()


def test_cover_cuts_leave_the_optimum_alone() -> None:
    # Their validity against every feasible selection is the core's test.
    rng = random.Random(9)
    for _ in range(20):
        data = Knapsack.sample(rng)
        m = Model()
        k = m.add(Knapsack(), name="k")
        m.maximize(k.total)
        prefixed = {f"k.{key}": value for key, value in data.items()}
        with_cuts, without = (
            solve(problem(m, prefixed)),
            solve(problem(m, prefixed, settings={"cuts": False})),
        )
        assert with_cuts.objective == pytest.approx(without.objective)


def test_cover_cuts_tighten_a_fractional_relaxation() -> None:
    m = Model()
    k = m.add(Knapsack(), name="k")
    m.maximize(k.total)
    data = {
        "k.items": ["a", "b", "c"],
        "k.value": {"a": 5, "b": 5, "c": 5},
        "k.weight": {"a": 2, "b": 2, "c": 2},
        "k.capacity": 5,
    }
    result = solve(problem(m, data))
    assert result.cuts > 0
    assert result.objective == pytest.approx(10.0)


def test_cover_cuts_read_a_port_through_the_variable_it_was_given() -> None:
    # pick is substituted by the model's own `take`, so the cuts must land on take's columns.
    m = Model()
    items = m.set("items")
    take = m.var("take", index=items, ub=1.0, vtype="bin")
    k = m.add(Knapsack(items=items, pick=take), name="k")
    m.maximize(k.total)
    data = {
        "items": ["a", "b", "c"],
        "k.value": {"a": 5, "b": 5, "c": 5},
        "k.weight": {"a": 2, "b": 2, "c": 2},
        "k.capacity": 5,
    }
    result = solve(problem(m, data))
    assert result.cuts > 0
    assert result.objective == pytest.approx(10.0)
    assert not any(name.startswith("k.pick") for name in result.values)


def test_lazy_subtour_elimination_completes_dfj() -> None:
    rng = random.Random(12)
    for _ in range(5):
        data = Circuit.sample(rng)
        mtz = solve_structure(Circuit, data, select="mtz")
        dfj = solve_structure(Circuit, data, select="dfj")
        assert dfj.status == mtz.status == "optimal"
        assert dfj.objective == pytest.approx(mtz.objective)


def _two_cycles() -> dict[str, object]:
    """Two cheap 2-cycles satisfy every degree row; only subtour cuts force the one tour."""
    nodes = ["a", "b", "c", "d"]
    arcs = [(u, v) for u in nodes for v in nodes if u != v]
    cheap = {("a", "b"), ("b", "a"), ("c", "d"), ("d", "c")}
    return {
        "nodes": nodes,
        "arcs": arcs,
        "length": {arc: 1 if arc in cheap else 10 for arc in arcs},
        "start": ["a"],
    }


def test_the_lazy_loop_cuts_the_subtours_the_degree_rows_admit() -> None:
    data = _two_cycles()
    dfj = solve_structure(Circuit, data, select="dfj")
    mtz = solve_structure(Circuit, data, select="mtz")
    assert dfj.cuts > 0
    assert dfj.objective == pytest.approx(22.0)  # two cheap arcs and two bridges
    assert mtz.objective == pytest.approx(22.0)


def test_circuit_keeps_its_projection_contract_through_the_cut_loop() -> None:
    report = verify_realizations(Circuit, Circuit.sample, samples=4, directions=4, slices=4, seed=3)
    assert report.ok, report.summary()


@pytest.mark.parametrize("structure", list(ORACLES), ids=[s.__name__ for s in ORACLES])
def test_every_oracle_structure_has_a_solvable_fallback(structure: type[Structure]) -> None:
    sample = getattr(structure, "sample")  # noqa: B009
    result = solve_structure(structure, sample(random.Random(0)), algorithms=False)
    assert result.status == "optimal" and result.objective is not None
    assert not math.isnan(result.objective)
