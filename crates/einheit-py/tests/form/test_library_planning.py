"""The library's Tiers C and D (§11.3, §11.4): planning blocks and a nested showcase.

Each structure keeps its projection contract in the harness, and beside each "the formulations
agree" stands a broken variant the harness must refuse, so the agreement is not vacuous. The
strength claims the docstrings make — the disaggregated linking and the facility-location
reformulation are tighter as LPs — are measured, and the lot-sizing algorithms (Wagner-Whitin, the
``(l, S)`` inequalities) are checked against the MIP.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import cast

import pytest

from einheit import solve
from einheit.form import DataGapError, Model, problem
from einheit.form.data import Elem
from einheit.form.library import (
    BestSubsetSelection,
    Cardinality,
    FacilityLocation,
    LotSizing,
    SetCover,
    SetPartition,
)
from einheit.form.solve import solve_structure
from einheit.form.structure import Formulation, Structure, formulation
from einheit.form.symbolic import ElementExpr, RelExpr
from einheit.form.verify import verify_realizations

Sampler = Callable[[random.Random], dict[str, object]]


def _capacitated(rng: random.Random) -> dict[str, object]:
    return LotSizing.sample(rng, capacitated=True)


# (structure, sampler, samples): lot sizing's facility-location formulation is quadratic in the
# periods, so it runs fewer samples to keep the suite quick.
CASES: list[tuple[type[Structure], Sampler, int]] = [
    (Cardinality, Cardinality.sample, 12),
    (FacilityLocation, FacilityLocation.sample, 8),
    (LotSizing, LotSizing.sample, 3),
    (LotSizing, _capacitated, 3),
    (SetCover, SetCover.sample, 12),
    (SetPartition, SetPartition.sample, 12),
    (BestSubsetSelection, BestSubsetSelection.sample, 6),
]


@pytest.mark.parametrize(
    ("structure", "sample", "samples"),
    CASES,
    ids=[f"{s.__name__}-{n}" for s, _, n in CASES],
)
def test_tiers_c_and_d_keep_their_projection_contract(
    structure: type[Structure], sample: Sampler, samples: int
) -> None:
    report = verify_realizations(structure, sample, samples=samples, directions=6, seed=7)
    assert report.ok, report.summary()
    assert report.solves > 0 and (report.reaches > 0 or len(structure.formulations()) == 1)


# -- the broken variants the harness must refuse ------------------------------------------------


class NoWeakLink(FacilityLocation):
    """Aggregated linking by the capacity row alone: a customer with no demand can then be
    served by a closed facility, which the disaggregated formulation forbids."""

    @formulation(default=True)
    def aggregated(self, f: Formulation) -> None:
        @f.forall(self.customers, name="served")
        def _(c: ElementExpr) -> RelExpr:  # pyright: ignore[reportUnusedFunction]
            return f.sum(self.links.where(lambda a: a.customer == c), lambda a: self.serve[a]) == 1

        @f.forall(self.facilities, name="capacity")
        def _(q: ElementExpr) -> RelExpr:  # pyright: ignore[reportUnusedFunction]
            load = f.sum(
                self.links.where(lambda a: a.facility == q),
                lambda a: self.demand[a.customer] * self.serve[a],
            )
            return load <= self.capacity[q] * self.open[q]

        fixed = f.sum(self.facilities, lambda q: self.fixed[q] * self.open[q])
        unit = f.sum(self.links, lambda a: self.unit[a] * self.demand[a.customer] * self.serve[a])
        f.charge(self.total, fixed + unit)


def _one_idle_customer(rng: random.Random) -> dict[str, object]:
    data = FacilityLocation.sample(rng)
    return {**data, "demand": {**cast("dict[str, int]", data["demand"]), "c0": 0}}


def test_the_weak_link_row_is_what_keeps_the_aggregated_formulation_exact() -> None:
    broken = verify_realizations(NoWeakLink, _one_idle_customer, samples=3, directions=6, seed=1)
    assert not broken.ok
    kept = verify_realizations(
        FacilityLocation, _one_idle_customer, samples=3, directions=6, seed=1
    )
    assert kept.ok, kept.summary()


class LeftoverStock(LotSizing):
    """The standard formulation without ``used``: it may make more than is ever demanded."""

    @formulation(default=True)
    def standard(self, f: Formulation) -> None:
        stock = f.var("stock", index=self.periods)

        @f.forall(self.periods, name="balance")
        def _(t: ElementExpr) -> RelExpr:  # pyright: ignore[reportUnusedFunction]
            upto = self.periods.where(lambda u: self.rank[u] <= self.rank[t])
            return stock[t] == f.sum(upto, lambda u: self.make[u] - self.demand[u])

        f.add(f.forall(self.periods, lambda t: self.make[t] <= self.capacity[t], name="capacity"))
        f.charge(
            self.cost,
            lambda t: (
                self.setup[t] * self.on[t] + self.unit[t] * self.make[t] + self.hold[t] * stock[t]
            ),
        )


def test_the_standard_formulation_must_use_everything_it_makes() -> None:
    report = verify_realizations(LeftoverStock, LotSizing.sample, samples=2, directions=6, seed=4)
    assert not report.ok


# -- strength ------------------------------------------------------------------------------------


def _bounds(model: Model, data: dict[str, object], name: str, form: str) -> tuple[float, float]:
    """The LP relaxation's bound and the optimum of one formulation."""
    flat = model.bind(data, select={name: form}).flat
    lp, ip = flat.solve(relax=True), flat.solve()
    assert lp.objective is not None and ip.objective is not None
    return lp.objective, ip.objective


def test_the_disaggregated_linking_is_the_tighter_relaxation() -> None:
    m = Model()
    fl = m.add(FacilityLocation(), name="fl")
    m.minimize(fl.total)
    rng = random.Random(11)
    strictly = 0
    for _ in range(4):
        drawn = FacilityLocation.sample(rng, facilities=3, customers=4)
        data = {f"fl.{k}": v for k, v in drawn.items()}
        weak, optimum = _bounds(m, data, "fl", "aggregated")
        strong, same = _bounds(m, data, "fl", "disaggregated")
        assert optimum == pytest.approx(same)
        assert weak <= strong + 1e-9 <= optimum + 2e-9
        strictly += strong > weak + 1e-9
    assert strictly > 0


def _lot_model() -> Model:
    m = Model()
    lots = m.add(LotSizing(), name="lots")
    m.minimize(m.sum(m.set("lots.periods"), lambda t: lots.cost[t]))
    return m


def test_the_facility_location_reformulation_is_integral_when_uncapacitated() -> None:
    m = _lot_model()
    rng = random.Random(5)
    for _ in range(5):
        data = {f"lots.{k}": v for k, v in LotSizing.sample(rng).items()}
        lp, optimum = _bounds(m, data, "lots", "facility_location")
        assert lp == pytest.approx(optimum)


# -- lot sizing's algorithms -----------------------------------------------------------------------


def test_the_ls_inequalities_leave_the_optimum_alone() -> None:
    # Their validity against every zero-stock-in plan is the core's test.
    rng = random.Random(8)
    m = _lot_model()
    for _ in range(8):
        data = LotSizing.sample(rng)
        prefixed = {f"lots.{k}": v for k, v in data.items()}
        with_cuts, without = (
            solve(problem(m, prefixed)),
            solve(problem(m, prefixed, settings={"cuts": False})),
        )
        assert with_cuts.objective == pytest.approx(without.objective)


def test_the_ls_inequalities_cut_off_the_standard_relaxation() -> None:
    # Each period makes its own demand; the standard LP pays half of a's setup, because a's
    # setup row allows the demand of a and b. The (l, S) cut for l = a, S = {a} says 5·on_a ≥ 5.
    data = {
        "lots.periods": ["a", "b"],
        "lots.rank": {"a": 1, "b": 2},
        "lots.demand": {"a": 5, "b": 5},
        "lots.setup": {"a": 10, "b": 10},
        "lots.hold": {"a": 100, "b": 0},
    }
    m = _lot_model()
    flat = m.bind(data, select={"lots": "standard"}).flat
    assert flat.solve(relax=True).objective == pytest.approx(15.0)
    result = solve(problem(m, data, select={"lots": "standard"}))
    assert result.cuts > 0
    assert result.objective == pytest.approx(20.0)


def test_wagner_whitin_honours_a_barred_and_a_forced_setup() -> None:
    # Carrying stock out of b costs 5 a unit, so b rarely makes for c.
    data = {
        "periods": ["a", "b", "c"],
        "rank": {"a": 1, "b": 2, "c": 3},
        "demand": {"a": 4, "b": 4, "c": 4},
        "setup": {"a": 10, "b": 10, "c": 10},
        "hold": {"a": 1, "b": 5, "c": 1},
    }
    expected: dict[str, tuple[dict[str, dict[Elem, tuple[float, float]]], float]] = {
        "free": ({}, 24.0),  # a makes for a and b, c for itself
        "c barred": ({"on": {"c": (0.0, 0.0)}}, 38.0),  # a makes everything
        "b forced": ({"on": {"b": (1.0, 1.0)}}, 30.0),  # every period makes its own
    }
    for case, (ports, objective) in expected.items():
        fast = solve_structure(LotSizing, data, ports=ports)
        mip = solve_structure(LotSizing, data, ports=ports, algorithms=False)
        assert fast.realization == {"s": "einheit.wagner_whitin"}, case
        assert fast.objective == pytest.approx(objective), case
        assert mip.objective == pytest.approx(objective), case


def test_wagner_whitin_steps_aside_for_a_finite_capacity() -> None:
    data = LotSizing.sample(random.Random(2), capacitated=True)
    result = solve_structure(LotSizing, data)
    assert result.realization == {"s": "standard"}
    assert any("does not apply" in n for n in result.notes)


# -- the nested showcase ---------------------------------------------------------------------------


def test_best_subset_selection_nests_cardinality_and_inherits_its_data_demand() -> None:
    m = Model()
    fit = m.add(BestSubsetSelection(), name="fit")
    m.minimize(fit.loss)
    drawn = BestSubsetSelection.sample(random.Random(3))
    data = {f"fit.{k}": v for k, v in drawn.items() if k != "bound"}
    report = m.check_data(data)
    assert not report.ok
    assert "fit.bound" in report.summary()
    with pytest.raises(DataGapError):
        m.bind(data)
    bound = cast("dict[str, int]", drawn["bound"])
    picks = {p.instance: p.formulation for p in m.bind({**data, "fit.bound": bound}).picks}
    assert picks == {"fit": "epigraph", "fit.epigraph.sparse": "big_m"}
