"""The 0-1 knapsack of mip_knapsack.py, modelled in Pyomo and solved by einheit's MILP solver.

Run it:

    uv run python examples/mip_knapsack_pyomo.py

The documentation page that embeds this file is at https://docs.einheit.tech/python/mip/.
"""

from __future__ import annotations

import warnings

import pyomo.environ as pyo
from pyomo.contrib.solver.common.factory import SolverFactory

import einheit
import einheit.pyomo  # registers SolverFactory("einheit")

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
    m = pyo.ConcreteModel()
    m.gear = pyo.Set(initialize=list(ITEMS))
    m.take = pyo.Var(m.gear, domain=pyo.Binary)
    m.value = pyo.Objective(expr=sum(ITEMS[n][0] * m.take[n] for n in m.gear), sense=pyo.maximize)
    m.capacity = pyo.Constraint(expr=sum(ITEMS[n][1] * m.take[n] for n in m.gear) <= CAPACITY)

    result = SolverFactory("einheit").solve(m)
    result.solution_loader.load_vars()
    assert abs(pyo.value(m.value) - 29.0) < 1e-6

    print(f"objective  {pyo.value(m.value):g}")
    for name in m.gear:
        if pyo.value(m.take[name]) > 0.5:
            print(f"pack       {name}")


if __name__ == "__main__":
    main()
