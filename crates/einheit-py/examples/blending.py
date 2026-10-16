"""Blending: mix raw ingredients into a batch that meets a specification, as
cheaply as possible.

The model is worth knowing for one detail. A blending specification is usually
written as a *proportion* — "at least 26% protein" — and a proportion is a ratio,
which is not linear. It becomes linear the moment you multiply through by the
batch size, and that rearrangement is the whole technique::

    (protein in the batch) / (batch size)  >=  0.26
     protein in the batch                  >=  0.26 * batch size

With a batch size fixed by the order, the right-hand side is a constant and the
constraint is an ordinary linear row. When the batch size is itself a variable,
move it to the left instead — ``sum (p_i - 0.26) * x_i >= 0`` — which is linear
as well.

Run it:

    uv run python examples/blending.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/blending/.
"""

from __future__ import annotations

import pyomo.environ as pyo
from pyomo.contrib.solver.common.factory import SolverFactory

import einheit.pyomo  # noqa: F401  (registers SolverFactory("einheit"))

# Price per kilogram, and composition as fractions of the ingredient's own weight.
INGREDIENTS = {
    "corn": {"cost": 0.28, "protein": 0.09, "fibre": 0.02},
    "soybean meal": {"cost": 0.52, "protein": 0.48, "fibre": 0.07},
    "wheat bran": {"cost": 0.31, "protein": 0.16, "fibre": 0.11},
    "fish meal": {"cost": 0.98, "protein": 0.62, "fibre": 0.01},
}

# The order: one batch of this many kilograms.
BATCH_KG = 1000.0
# The specification, as fractions of the finished batch.
MIN_PROTEIN = 0.26
MAX_FIBRE = 0.04
# Fish meal is supply-limited this month.
FISH_MEAL_MAX_KG = 100.0


def build_model() -> pyo.ConcreteModel:
    m = pyo.ConcreteModel()

    m.ingredients = pyo.Set(initialize=list(INGREDIENTS))

    def _bounds(m: pyo.ConcreteModel, i: str):
        return (0.0, FISH_MEAL_MAX_KG if i == "fish meal" else BATCH_KG)

    # One variable per ingredient: kilograms of it in the batch.
    m.amount = pyo.Var(m.ingredients, domain=pyo.NonNegativeReals, bounds=_bounds)

    m.cost = pyo.Objective(
        expr=sum(INGREDIENTS[i]["cost"] * m.amount[i] for i in m.ingredients),
        sense=pyo.minimize,
    )

    # The batch is exactly the size the order asks for.
    m.batch = pyo.Constraint(expr=sum(m.amount[i] for i in m.ingredients) == BATCH_KG)

    # The two specification rows, already multiplied through by the batch size.
    m.protein = pyo.Constraint(
        expr=sum(INGREDIENTS[i]["protein"] * m.amount[i] for i in m.ingredients)
        >= MIN_PROTEIN * BATCH_KG
    )
    m.fibre = pyo.Constraint(
        expr=sum(INGREDIENTS[i]["fibre"] * m.amount[i] for i in m.ingredients)
        <= MAX_FIBRE * BATCH_KG
    )
    return m


def main() -> None:
    m = build_model()

    results = SolverFactory("einheit").solve(m)
    results.solution_loader.load_vars()

    kg = {i: pyo.value(m.amount[i]) for i in INGREDIENTS}
    total_weight = sum(kg.values())
    total_protein = sum(INGREDIENTS[i]["protein"] * w for i, w in kg.items())
    total_fibre = sum(INGREDIENTS[i]["fibre"] * w for i, w in kg.items())
    total_cost = sum(INGREDIENTS[i]["cost"] * w for i, w in kg.items())

    print("batch (kg)")
    for i, w in kg.items():
        print(f"  {i:<22}{w:>10.2f}")
    protein_pct = 100.0 * total_protein / total_weight
    fibre_pct = 100.0 * total_fibre / total_weight

    print("composition")
    print(f"  {'batch weight':<22}{total_weight:>10.2f} kg")
    print(f"  {'protein':<22}{protein_pct:>10.2f} % (min {100.0 * MIN_PROTEIN:.0f})")
    print(f"  {'fibre':<22}{fibre_pct:>10.2f} % (max {100.0 * MAX_FIBRE:.0f})")
    print("cost")
    print(f"  {'batch total':<22}{total_cost:>10.2f}")

    # The example is also its own check: the batch is the right size and meets
    # the specification it was written against.
    assert abs(total_weight - BATCH_KG) < 1e-3, f"batch weight: {total_weight}"
    assert total_protein >= MIN_PROTEIN * BATCH_KG - 1e-3, f"protein short: {total_protein}"
    assert total_fibre <= MAX_FIBRE * BATCH_KG + 1e-3, f"fibre over: {total_fibre}"


if __name__ == "__main__":
    main()
