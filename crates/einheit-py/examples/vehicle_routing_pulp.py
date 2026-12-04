"""Vehicle routing, modelled in PuLP: two vans deliver a bakery's orders to eight shops, and the
model decides which van serves which shop and in which order, so the vans drive the fewest
kilometres without carrying more than they hold.

Run it:

    uv run python examples/vehicle_routing_pulp.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/vehicle-routing/.
"""

from __future__ import annotations

import itertools
import math
import warnings

import pulp

import einheit
from einheit.pulp import EinheitSolver

warnings.filterwarnings("ignore", category=einheit.PreviewWarning)

# Each shop's position in km east and north of the bakery, and the crates it ordered.
SHOPS = {
    "Ash": (1.0, 4.0, 5),
    "Birch": (3.0, 5.5, 4),
    "Cedar": (5.5, 4.5, 7),
    "Elm": (6.0, 1.0, 3),
    "Fir": (4.0, -2.5, 6),
    "Hazel": (1.5, -4.0, 5),
    "Lime": (-2.5, -3.0, 4),
    "Oak": (-3.5, 1.5, 6),
}
VANS = 2
CAPACITY = 22  # crates a van holds

DEPOT = "bakery"
PLACES = [DEPOT, *SHOPS]
POS = {DEPOT: (0.0, 0.0), **{s: (x, y) for s, (x, y, _) in SHOPS.items()}}
DEMAND = {s: d for s, (_, _, d) in SHOPS.items()}
# Distances in a straight line, in km to one decimal.
KM = {(i, j): round(math.dist(POS[i], POS[j]), 1) for i in PLACES for j in PLACES if i != j}


def build_model() -> tuple[pulp.LpProblem, dict, dict]:
    prob = pulp.LpProblem("vehicle_routing", pulp.LpMinimize)

    # drive[i, j] is 1 if a van drives straight from i to j.
    drive = {(i, j): pulp.LpVariable(f"drive_{i}_{j}", cat="Binary") for (i, j) in KM}
    # load[s] is how many crates the van has delivered once it leaves shop s.
    load = {s: pulp.LpVariable(f"load_{s}", DEMAND[s], CAPACITY) for s in SHOPS}

    prob += pulp.lpSum(KM[a] * drive[a] for a in KM)

    # Every shop is entered once and left once.
    for s in SHOPS:
        prob += pulp.lpSum(drive[i, s] for i in PLACES if i != s) == 1, f"enter_{s}"
        prob += pulp.lpSum(drive[s, j] for j in PLACES if j != s) == 1, f"leave_{s}"
    # At most VANS rounds leave the bakery, and every one comes back.
    prob += pulp.lpSum(drive[DEPOT, s] for s in SHOPS) <= VANS, "vans"
    prob += (
        pulp.lpSum(drive[DEPOT, s] for s in SHOPS) == pulp.lpSum(drive[s, DEPOT] for s in SHOPS),
        "return",
    )
    # If a van drives from shop i to shop j, it has delivered j's crates on top of i's. The row
    # is switched off by CAPACITY when it does not, and it also rules out a loop of shops that
    # never returns to the bakery.
    for i in SHOPS:
        for j in SHOPS:
            if i != j:
                prob += (
                    load[j] >= load[i] + DEMAND[j] - CAPACITY * (1 - drive[i, j]),
                    f"load_{i}_{j}",
                )
    return prob, drive, load


def rounds(drive: dict) -> list[list[str]]:
    """Each van's shops in the order it visits them, read off the solution."""
    used = {a for a, v in drive.items() if v.value() > 0.5}
    out = []
    for first in sorted(j for (i, j) in used if i == DEPOT):
        stops, here = [], first
        while here != DEPOT:
            stops.append(here)
            here = next(j for (i, j) in used if i == here)
        # A round driven backwards is as long, so print each one starting from the end whose
        # name comes first: the output is then the same whichever direction the solver chose.
        out.append(stops if stops[0] < stops[-1] else stops[::-1])
    return sorted(out)


def main() -> None:
    prob, drive, _ = build_model()
    prob.solve(EinheitSolver(msg=False))
    assert pulp.LpStatus[prob.status] == "Optimal"

    total = 0.0
    for n, stops in enumerate(rounds(drive), 1):
        path = [DEPOT, *stops, DEPOT]
        km = sum(KM[a, b] for a, b in itertools.pairwise(path))
        crates = sum(DEMAND[s] for s in stops)
        total += km
        print(f"van {n}: {' -> '.join(path)}")
        print(f"       {km:.1f} km, {crates} crates")
        # The example is also its own check: no van carries more than it holds.
        assert crates <= CAPACITY
    print(f"total: {total:.1f} km")

    # Every shop is served, once.
    served = sorted(s for stops in rounds(drive) for s in stops)
    assert served == sorted(SHOPS)
    assert abs(total - pulp.value(prob.objective)) < 1e-6


if __name__ == "__main__":
    main()
