"""The diet problem: buy the cheapest set of foods that still meets every
nutritional minimum.

George Stigler posed it in 1945 — what is the least a person can spend and still
eat adequately? — and answered it with a heuristic, because no method he knew of
could solve a system that size. It became the first large-scale test of the
simplex method two years later, and it is still the clearest example of a model
whose answer nobody can guess.

The food and nutrient figures below are illustrative round numbers chosen to
keep the model readable. They are not Stigler's table and not a dietary
recommendation.

Run it:

    uv run python examples/diet.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/diet/.
"""

from __future__ import annotations

import pyomo.environ as pyo
from pyomo.contrib.solver.common.factory import SolverFactory

import einheit.pyomo  # noqa: F401  (registers SolverFactory("einheit"))

NUTRIENTS = ["energy (kcal)", "protein (g)", "calcium (mg)", "iron (mg)"]

# The daily minimum for each nutrient, in the order of NUTRIENTS.
MINIMUMS = {"energy (kcal)": 2000.0, "protein (g)": 55.0, "calcium (mg)": 800.0, "iron (mg)": 10.0}

# Nobody eats nine servings of one thing, so each food is capped. Without a cap
# the cheapest single energy source wins outright and the answer is inedible.
MAX_SERVINGS = 4.0

# Cost per serving.
COST = {
    "oatmeal": 0.18,
    "chicken": 1.12,
    "eggs": 0.44,
    "milk": 0.28,
    "beans": 0.35,
    "spinach": 0.52,
}

# What one serving contains, in the order of NUTRIENTS above.
CONTENT = {
    "oatmeal": [380.0, 13.0, 54.0, 4.2],
    "chicken": [165.0, 31.0, 15.0, 1.0],
    "eggs": [156.0, 13.0, 56.0, 1.8],
    "milk": [160.0, 8.0, 300.0, 0.1],
    "beans": [127.0, 9.0, 50.0, 2.1],
    "spinach": [23.0, 3.0, 99.0, 2.7],
}

FOODS = list(COST)


def build_model() -> pyo.ConcreteModel:
    m = pyo.ConcreteModel()

    m.foods = pyo.Set(initialize=FOODS)
    m.nutrients = pyo.Set(initialize=NUTRIENTS)

    # One variable per food: how many servings to buy. Continuous — half a
    # serving is a real quantity here.
    m.servings = pyo.Var(m.foods, domain=pyo.NonNegativeReals, bounds=(0.0, MAX_SERVINGS))

    m.cost = pyo.Objective(
        expr=sum(COST[f] * m.servings[f] for f in m.foods),
        sense=pyo.minimize,
    )

    # One constraint per nutrient: the diet must supply at least the minimum.
    def _minimum(m: pyo.ConcreteModel, n: str):
        j = NUTRIENTS.index(n)
        return sum(CONTENT[f][j] * m.servings[f] for f in m.foods) >= MINIMUMS[n]

    m.minimum = pyo.Constraint(m.nutrients, rule=_minimum)
    return m


def main() -> None:
    m = build_model()

    results = SolverFactory("einheit").solve(m)
    results.solution_loader.load_vars()

    bought = {f: pyo.value(m.servings[f]) for f in FOODS}
    total = sum(COST[f] * q for f, q in bought.items())

    print("servings")
    for f, q in bought.items():
        print(f"  {f:<22}{q:>10.2f}")
    print("nutrients supplied")
    for j, n in enumerate(NUTRIENTS):
        supplied = sum(CONTENT[f][j] * q for f, q in bought.items())
        print(f"  {n:<22}{supplied:>10.2f} of {MINIMUMS[n]:.0f} required")
    print("cost")
    print(f"  {'daily total':<22}{total:>10.2f}")

    # The example is also its own check: every minimum is met, within the
    # tolerance the solver reports feasibility at.
    for j, n in enumerate(NUTRIENTS):
        supplied = sum(CONTENT[f][j] * q for f, q in bought.items())
        assert supplied >= MINIMUMS[n] - 1e-4, f"{n} short: {supplied}"
    for f, q in bought.items():
        assert -1e-6 <= q <= MAX_SERVINGS + 1e-6, f"{f}: {q}"


if __name__ == "__main__":
    main()
