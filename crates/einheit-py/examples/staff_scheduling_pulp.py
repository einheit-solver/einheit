"""Staff scheduling, modelled in PuLP: decide how many people start a shift at each hour of the
day, so that every period of a 24-hour operation is covered at the lowest total cost.

The same model as staff_scheduling.py, built with PuLP instead of Pyomo. It solves the model
twice — once as a linear program, once with the integer requirement — and prints both answers
beside the linear one rounded up.

Run it:

    uv run python examples/staff_scheduling_pulp.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/staff-scheduling/.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping

import pulp

import einheit
from einheit.pulp import EinheitSolver

warnings.filterwarnings("ignore", category=einheit.PreviewWarning)

# The day is eight periods of three hours, named by the hour each one starts.
PERIODS = [0, 3, 6, 9, 12, 15, 18, 21]
# A shift is nine hours long, so it covers the period it starts in and the next two.
SHIFT_PERIODS = 3

# People needed on duty in each period.
REQUIRED = {0: 4, 3: 4, 6: 7, 9: 10, 12: 14, 15: 14, 18: 8, 21: 8}
# Cost of one person working a shift that starts at this hour. Night starts pay more.
COST = {0: 104, 3: 108, 6: 88, 9: 80, 12: 88, 15: 96, 18: 92, 21: 120}


def covers(start: int, period: int) -> bool:
    """Whether a shift starting at `start` is on duty during `period`, wrapping past midnight."""
    first = PERIODS.index(start)
    return PERIODS.index(period) in {(first + k) % len(PERIODS) for k in range(SHIFT_PERIODS)}


def build_model() -> tuple[pulp.LpProblem, dict[int, pulp.LpVariable]]:
    prob = pulp.LpProblem("staff_scheduling", pulp.LpMinimize)

    # One variable per shift start: how many people begin work at that hour.
    start = {s: pulp.LpVariable(f"start_{s:02d}", lowBound=0, cat="Integer") for s in PERIODS}

    prob += pulp.lpSum(COST[s] * start[s] for s in PERIODS)

    # Every period has at least the people it needs on duty.
    for t in PERIODS:
        prob += pulp.lpSum(start[s] for s in PERIODS if covers(s, t)) >= REQUIRED[t], f"cover_{t}"
    return prob, start


def main() -> None:
    prob, start = build_model()

    # The linear relaxation: the same model with the integer requirement dropped.
    prob.solve(EinheitSolver(mip=False, msg=False))
    assert pulp.LpStatus[prob.status] == "Optimal"
    # Rounded to six places to drop the solver's floating-point noise; `+ 0.0` turns a -0.0
    # into 0.0, so it prints without a sign.
    relaxed = {s: round(start[s].value(), 6) + 0.0 for s in PERIODS}

    # The integer model, solved by branch and bound.
    prob.solve(EinheitSolver(msg=False))
    assert pulp.LpStatus[prob.status] == "Optimal"
    integer = {s: round(start[s].value()) for s in PERIODS}

    rounded = {s: math.ceil(relaxed[s]) for s in PERIODS}

    def cost(plan: Mapping[int, float]) -> float:
        return sum(COST[s] * plan[s] for s in PERIODS)

    print(f"{'shift start':<14}{'relaxation':>12}{'rounded up':>12}{'integer':>12}")
    for s in PERIODS:
        label = f"{s:02d}:00"
        print(f"{label:<14}{relaxed[s]:>12.2f}{rounded[s]:>12d}{integer[s]:>12d}")
    print(f"{'cost':<14}{cost(relaxed):>12.2f}{cost(rounded):>12.2f}{cost(integer):>12.2f}")
    gap = (cost(integer) - cost(relaxed)) / cost(integer)
    print(f"gap between the relaxation and the integer optimum: {gap:.2%}")

    # The example is also its own check: every period is covered, and the three costs are the
    # ones the page states.
    for t in PERIODS:
        on_duty = sum(integer[s] for s in PERIODS if covers(s, t))
        assert on_duty >= REQUIRED[t], f"period {t:02d}:00 short: {on_duty}"
    assert abs(cost(relaxed) - 2168.0) < 1e-6
    assert cost(rounded) == 2416
    assert cost(integer) == 2196


if __name__ == "__main__":
    main()
