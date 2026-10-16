"""The 0-1 knapsack of mip_knapsack.py, modelled in PuLP and solved by einheit's MILP solver.

Run it:

    uv run python examples/mip_knapsack_pulp.py

The documentation page that embeds this file is at https://docs.einheit.tech/python/mip/.
"""

from __future__ import annotations

import warnings

import pulp

import einheit
from einheit.pulp import EinheitSolver

warnings.filterwarnings("ignore", category=einheit.PreviewWarning)

# name: (value, weight in kg)
ITEMS = {
    "tent": (12, 5),
    "stove": (9, 4),
    "lantern": (7, 3),
    "rope": (4, 2),
    "camera": (15, 7),
    "books": (6, 3),
}
CAPACITY = 13


def main() -> None:
    prob = pulp.LpProblem("knapsack", pulp.LpMaximize)
    take = {name: pulp.LpVariable(name, cat="Binary") for name in ITEMS}
    prob += pulp.lpSum(ITEMS[n][0] * take[n] for n in ITEMS)
    prob += pulp.lpSum(ITEMS[n][1] * take[n] for n in ITEMS) <= CAPACITY, "capacity"

    prob.solve(EinheitSolver(msg=False))
    assert pulp.LpStatus[prob.status] == "Optimal"
    assert abs(pulp.value(prob.objective) - 29.0) < 1e-6

    print(f"objective  {pulp.value(prob.objective):g}")
    for name in ITEMS:
        if take[name].varValue > 0.5:
            print(f"pack       {name}")


if __name__ == "__main__":
    main()
