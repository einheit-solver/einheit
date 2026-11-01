"""Facility location, modelled in PuLP: choose which plants to open and how to ship from them to
the warehouses, paying a fixed cost for each plant opened and a per-unit cost on each route.

The same model as facility_location.py, built with PuLP instead of Pyomo. A binary variable
per plant decides whether it opens, and one linking row per plant lets the plant ship only if
it is open, and only up to its capacity.

Run it:

    uv run python examples/facility_location_pulp.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/facility-location/.
"""

from __future__ import annotations

import warnings

import pulp

import einheit
from einheit.pulp import EinheitSolver

warnings.filterwarnings("ignore", category=einheit.PreviewWarning)

PLANTS = ["antwerp", "bilbao", "cork", "dresden"]
WAREHOUSES = ["north", "east", "south", "west"]

# Cost of opening each plant, paid once whatever it ships.
FIXED = {"antwerp": 800.0, "bilbao": 700.0, "cork": 350.0, "dresden": 900.0}
# Units each plant can make if it is opened.
CAPACITY = {"antwerp": 250.0, "bilbao": 200.0, "cork": 160.0, "dresden": 220.0}
# Units each warehouse must receive.
DEMAND = {"north": 90.0, "east": 110.0, "south": 100.0, "west": 100.0}

# Cost of shipping one unit, one row per plant, in the order of WAREHOUSES.
COST_ROWS = {
    "antwerp": [4.0, 6.0, 9.0, 5.0],
    "bilbao": [5.0, 3.0, 8.0, 6.0],
    "cork": [7.0, 8.0, 2.0, 4.0],
    "dresden": [3.0, 5.0, 7.0, 6.0],
}
COST = {(p, w): COST_ROWS[p][j] for p in PLANTS for j, w in enumerate(WAREHOUSES)}


def build_model() -> tuple[
    pulp.LpProblem, dict[str, pulp.LpVariable], dict[tuple[str, str], pulp.LpVariable]
]:
    prob = pulp.LpProblem("facility_location", pulp.LpMinimize)

    # One yes/no decision per plant: 1 opens it, 0 leaves it closed.
    is_open = {p: pulp.LpVariable(f"open_{p}", cat="Binary") for p in PLANTS}
    # One variable per route: how many units travel from plant p to warehouse w.
    ship = {
        (p, w): pulp.LpVariable(f"ship_{p}_{w}", lowBound=0) for p in PLANTS for w in WAREHOUSES
    }

    prob += pulp.lpSum(FIXED[p] * is_open[p] for p in PLANTS) + pulp.lpSum(
        COST[p, w] * ship[p, w] for p in PLANTS for w in WAREHOUSES
    )

    # The linking row: a closed plant ships nothing, an open one up to its capacity.
    for p in PLANTS:
        prob += pulp.lpSum(ship[p, w] for w in WAREHOUSES) <= CAPACITY[p] * is_open[p], f"cap_{p}"

    # Every warehouse is served in full.
    for w in WAREHOUSES:
        prob += pulp.lpSum(ship[p, w] for p in PLANTS) >= DEMAND[w], f"demand_{w}"
    return prob, is_open, ship


def main() -> None:
    prob, is_open, ship = build_model()

    # The linear relaxation, for its cost: the bound the integer search starts from.
    prob.solve(EinheitSolver(mip=False, msg=False))
    assert pulp.LpStatus[prob.status] == "Optimal"
    relaxed_cost = pulp.value(prob.objective)

    prob.solve(EinheitSolver(msg=False))
    assert pulp.LpStatus[prob.status] == "Optimal"
    opened = [p for p in PLANTS if is_open[p].value() > 0.5]
    moved = {(p, w): ship[p, w].value() for p in PLANTS for w in WAREHOUSES}

    print("plants opened")
    for p in opened:
        out = sum(moved[p, w] for w in WAREHOUSES)
        print(f"  {p:<22}{out:>10.2f} of {CAPACITY[p]:.0f} capacity")
    print("shipments")
    for p in PLANTS:
        for w in WAREHOUSES:
            if moved[p, w] > 1e-6:
                print(f"  {f'{p} -> {w}':<22}{moved[p, w]:>10.2f}")
    opening = sum(FIXED[p] for p in opened)
    shipping = sum(COST[p, w] * moved[p, w] for p in PLANTS for w in WAREHOUSES)
    print("cost")
    print(f"  {'opening':<22}{opening:>10.2f}")
    print(f"  {'shipping':<22}{shipping:>10.2f}")
    print(f"  {'total':<22}{opening + shipping:>10.2f}")
    print(f"  {'linear relaxation':<22}{relaxed_cost:>10.2f}")

    # The example is also its own check: every warehouse is served, nothing leaves a closed
    # plant or exceeds an open one, and the total is the one the page states.
    for w in WAREHOUSES:
        received = sum(moved[p, w] for p in PLANTS)
        assert received >= DEMAND[w] - 1e-4, f"{w} short: {received}"
    for p in PLANTS:
        sent = sum(moved[p, w] for w in WAREHOUSES)
        limit = CAPACITY[p] if p in opened else 0.0
        assert sent <= limit + 1e-4, f"{p} ships {sent} with room for {limit}"
    assert opened == ["antwerp", "cork"]
    assert abs(opening + shipping - 2810.0) < 1e-4


if __name__ == "__main__":
    main()
