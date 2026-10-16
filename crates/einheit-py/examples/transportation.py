"""The transportation problem: ship goods from plants to warehouses at the
lowest total cost, without exceeding what any plant can make or leaving any
warehouse short.

This is the first model most people meet where the variables are *indexed* — one
per (plant, warehouse) pair rather than one per named thing. The formulation
stays two lines; the model grows with the data.

Run it:

    uv run python examples/transportation.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/transportation/.
"""

from __future__ import annotations

import pyomo.environ as pyo
from pyomo.contrib.solver.common.factory import SolverFactory

import einheit.pyomo  # noqa: F401  (registers SolverFactory("einheit"))

PLANTS = ["antwerp", "bilbao", "cork"]
WAREHOUSES = ["north", "east", "south", "west"]

# Units each plant can make this period.
SUPPLY = {"antwerp": 120.0, "bilbao": 150.0, "cork": 130.0}
# Units each warehouse must receive.
DEMAND = {"north": 90.0, "east": 110.0, "south": 100.0, "west": 100.0}

# Cost of shipping one unit, one row per plant, in the order of WAREHOUSES.
COST_ROWS = {
    "antwerp": [4.0, 6.0, 9.0, 5.0],
    "bilbao": [5.0, 3.0, 8.0, 6.0],
    "cork": [7.0, 8.0, 2.0, 4.0],
}
COST = {(p, w): COST_ROWS[p][j] for p in PLANTS for j, w in enumerate(WAREHOUSES)}


def build_model() -> pyo.ConcreteModel:
    m = pyo.ConcreteModel()

    m.plants = pyo.Set(initialize=PLANTS)
    m.warehouses = pyo.Set(initialize=WAREHOUSES)

    # One variable per route: how many units travel from plant p to warehouse w.
    m.ship = pyo.Var(m.plants, m.warehouses, domain=pyo.NonNegativeReals)

    m.cost = pyo.Objective(
        expr=sum(COST[p, w] * m.ship[p, w] for p in m.plants for w in m.warehouses),
        sense=pyo.minimize,
    )

    # Nothing leaves a plant that it did not make.
    def _supply(m: pyo.ConcreteModel, p: str):
        return sum(m.ship[p, w] for w in m.warehouses) <= SUPPLY[p]

    m.supply = pyo.Constraint(m.plants, rule=_supply)

    # Every warehouse is served in full.
    def _demand(m: pyo.ConcreteModel, w: str):
        return sum(m.ship[p, w] for p in m.plants) >= DEMAND[w]

    m.demand = pyo.Constraint(m.warehouses, rule=_demand)
    return m


def main() -> None:
    m = build_model()

    results = SolverFactory("einheit").solve(m)
    results.solution_loader.load_vars()

    moved = {(p, w): pyo.value(m.ship[p, w]) for p in PLANTS for w in WAREHOUSES}

    print("shipments")
    for p in PLANTS:
        for w in WAREHOUSES:
            if moved[p, w] > 1e-6:
                print(f"  {f'{p} -> {w}':<22}{moved[p, w]:>10.2f}")
    print("plant output")
    for p in PLANTS:
        out = sum(moved[p, w] for w in WAREHOUSES)
        print(f"  {p:<22}{out:>10.2f} of {SUPPLY[p]:.0f} available")
    total = sum(COST[p, w] * moved[p, w] for p in PLANTS for w in WAREHOUSES)
    print("cost")
    print(f"  {'total shipping':<22}{total:>10.2f}")

    # The example is also its own check: every warehouse is served, no plant
    # over-ships, and nothing travels backwards.
    for w in WAREHOUSES:
        received = sum(moved[p, w] for p in PLANTS)
        assert received >= DEMAND[w] - 1e-4, f"{w} short: {received}"
    for p in PLANTS:
        sent = sum(moved[p, w] for w in WAREHOUSES)
        assert sent <= SUPPLY[p] + 1e-4, f"{p} over-ships: {sent}"


if __name__ == "__main__":
    main()
