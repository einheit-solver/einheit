"""Product mix: how much of each product to make when the products compete for
the same limited resources.

A workshop builds desks and bookcases. Both pass through carpentry and
finishing, and both stations have a fixed number of hours per week. Each product
earns a known profit per unit. The question is how many of each to build.

Run it:

    uv run python examples/product_mix.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/product-mix/.
"""

from __future__ import annotations

import pyomo.environ as pyo
from pyomo.contrib.solver.common.factory import SolverFactory

import einheit.pyomo  # noqa: F401  (registers SolverFactory("einheit"))

# Profit per unit, in currency units.
DESK_PROFIT = 160.0
BOOKCASE_PROFIT = 90.0

# Hours consumed per unit at each station.
CARPENTRY_PER_DESK = 3.0
CARPENTRY_PER_BOOKCASE = 2.0
FINISHING_PER_DESK = 2.0
FINISHING_PER_BOOKCASE = 1.0

# Hours available per week at each station.
CARPENTRY_HOURS = 300.0
FINISHING_HOURS = 180.0


def build_model() -> pyo.ConcreteModel:
    m = pyo.ConcreteModel()

    # One variable per product: how many units to build this week. Both are
    # continuous and non-negative — a fractional desk is work in progress.
    m.desks = pyo.Var(domain=pyo.NonNegativeReals)
    m.bookcases = pyo.Var(domain=pyo.NonNegativeReals)

    m.profit = pyo.Objective(
        expr=DESK_PROFIT * m.desks + BOOKCASE_PROFIT * m.bookcases,
        sense=pyo.maximize,
    )

    m.carpentry = pyo.Constraint(
        expr=CARPENTRY_PER_DESK * m.desks + CARPENTRY_PER_BOOKCASE * m.bookcases <= CARPENTRY_HOURS
    )
    m.finishing = pyo.Constraint(
        expr=FINISHING_PER_DESK * m.desks + FINISHING_PER_BOOKCASE * m.bookcases <= FINISHING_HOURS
    )
    return m


def main() -> None:
    m = build_model()

    results = SolverFactory("einheit").solve(m)
    results.solution_loader.load_vars()

    d = pyo.value(m.desks)
    b = pyo.value(m.bookcases)
    profit = DESK_PROFIT * d + BOOKCASE_PROFIT * b

    print("build")
    print(f"  {'desks':<22}{d:>10.2f}")
    print(f"  {'bookcases':<22}{b:>10.2f}")
    print("resource use")
    carpentry = CARPENTRY_PER_DESK * d + CARPENTRY_PER_BOOKCASE * b
    finishing = FINISHING_PER_DESK * d + FINISHING_PER_BOOKCASE * b
    print(f"  {'carpentry hours':<22}{carpentry:>10.2f} of {CARPENTRY_HOURS:.0f}")
    print(f"  {'finishing hours':<22}{finishing:>10.2f} of {FINISHING_HOURS:.0f}")
    print("profit")
    print(f"  {'total':<22}{profit:>10.2f}")

    # The example is also its own check: these are the values the page publishes.
    assert abs(d - 60.0) < 1e-3, f"desks: {d}"
    assert abs(b - 60.0) < 1e-3, f"bookcases: {b}"
    assert abs(profit - 15_000.0) < 1e-2, f"profit: {profit}"


if __name__ == "__main__":
    main()
