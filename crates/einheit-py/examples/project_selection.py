"""Project selection: choose which projects to fund from a fixed budget, for the most total value,
subject to rules about which projects go together.

Each project is a yes/no decision. The budget is an ordinary knapsack row; the rules — one
project needs another, two projects exclude each other, at least one of a group must go ahead
— are each one linear row on those yes/no variables. The example solves the model, then
solves it again without each rule in turn, to show what every rule changes.

Run it:

    uv run python examples/project_selection.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/project-selection/.
"""

from __future__ import annotations

import warnings

import pyomo.environ as pyo
from pyomo.contrib.solver.common.factory import SolverFactory

import einheit
import einheit.pyomo  # registers SolverFactory("einheit")

warnings.filterwarnings("ignore", category=einheit.PreviewWarning)

# name: (cost, value), both in thousands.
PROJECTS = {
    "platform": (75, 80),
    "dashboard": (40, 115),
    "crm_upgrade": (35, 65),
    "crm_replace": (35, 95),
    "audit": (65, 40),
    "sso": (55, 85),
    "backups": (35, 20),
    "app": (50, 50),
}
BUDGET = 180
# The security projects: at least one of them must go ahead.
SECURITY = ["audit", "sso", "backups"]

# Each rule is one linear row on the yes/no variables.
RULES = {
    # The dashboard reads the platform's data, so it can only go ahead if the platform does.
    "dashboard_needs_platform": lambda pick: pick["dashboard"] <= pick["platform"],
    # The two CRM projects are alternatives: fund one or neither.
    "one_crm_project": lambda pick: pick["crm_upgrade"] + pick["crm_replace"] <= 1,
    # The security plan needs at least one of its projects.
    "security_minimum": lambda pick: sum(pick[p] for p in SECURITY) >= 1,
}


def build_model(without: str | None = None) -> pyo.ConcreteModel:
    """The model with every rule, or with every rule except `without`."""
    m = pyo.ConcreteModel()
    m.projects = pyo.Set(initialize=list(PROJECTS))

    # One yes/no decision per project: 1 funds it.
    m.pick = pyo.Var(m.projects, domain=pyo.Binary)

    m.value = pyo.Objective(
        expr=sum(PROJECTS[p][1] * m.pick[p] for p in m.projects), sense=pyo.maximize
    )
    m.budget = pyo.Constraint(expr=sum(PROJECTS[p][0] * m.pick[p] for p in m.projects) <= BUDGET)

    for name, rule in RULES.items():
        if name != without:
            m.add_component(name, pyo.Constraint(expr=rule(m.pick)))
    return m


def solve(without: str | None = None) -> list[str]:
    """The projects funded by the optimal plan."""
    m = build_model(without)
    SolverFactory("einheit").solve(m).solution_loader.load_vars()
    return [p for p in PROJECTS if pyo.value(m.pick[p]) > 0.5]


def total(picked: list[str], column: int) -> int:
    return sum(PROJECTS[p][column] for p in picked)


def main() -> None:
    picked = solve()

    print("selected")
    for p in picked:
        cost, value = PROJECTS[p]
        print(f"  {p:<16}cost {cost:>4}   value {value:>4}")
    cost, value = total(picked, 0), total(picked, 1)
    print(f"  {'total':<16}cost {cost:>4}   value {value:>4}   budget {BUDGET}")
    print("without one rule")
    for name in RULES:
        other = solve(without=name)
        print(f"  {name:<26}value {total(other, 1):>4}   {' '.join(other)}")

    # The example is also its own check: the plan fits the budget, keeps every rule, and is the
    # one the page states.
    assert total(picked, 0) <= BUDGET
    assert "dashboard" not in picked or "platform" in picked
    assert not ("crm_upgrade" in picked and "crm_replace" in picked)
    assert any(p in picked for p in SECURITY)
    assert picked == ["platform", "dashboard", "sso"]
    assert total(picked, 1) == 280


if __name__ == "__main__":
    main()
