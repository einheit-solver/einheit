"""Gate assignment, modelled in PuLP: eight flights are on the ground in the first two hours of the
morning, and the model gives each one a gate or the remote stand, so no two aircraft are at one
gate at the same time, every aircraft fits where it parks, and passengers spend the fewest
minutes getting from the aircraft to the terminal.

Run it:

    uv run python examples/gate_assignment_pulp.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/gate-assignment/.
"""

from __future__ import annotations

import warnings

import pulp

import einheit
from einheit.pulp import EinheitSolver

warnings.filterwarnings("ignore", category=einheit.PreviewWarning)

# Each flight: when it arrives and when it leaves, in minutes after 06:00, whether the aircraft
# is a wide-body, and how many passengers it brings.
FLIGHTS = {
    "101": (0, 45, False, 150),
    "102": (10, 70, True, 280),
    "103": (25, 65, False, 120),
    "104": (35, 90, True, 310),
    "105": (50, 85, False, 160),
    "106": (65, 110, False, 145),
    "107": (80, 140, True, 260),
    "108": (90, 130, False, 170),
}
# Each gate: whether a wide-body fits, and the minutes from the aircraft to the terminal. The
# remote stand is reached by bus; it has room for every aircraft.
GATES = {"A1": (False, 2), "A2": (False, 5), "B1": (True, 3), "remote": (True, 12)}
BUFFER = 10  # minutes between one aircraft leaving a gate and the next arriving


def fits(f: str, g: str) -> bool:
    return GATES[g][0] or not FLIGHTS[f][2]


def clash(f: str, k: str) -> bool:
    """Whether f and k are at the airport at once, the buffer included."""
    (arrive_f, leave_f, *_), (arrive_k, leave_k, *_) = FLIGHTS[f], FLIGHTS[k]
    return arrive_f < leave_k + BUFFER and arrive_k < leave_f + BUFFER


def build_model() -> tuple[pulp.LpProblem, dict]:
    prob = pulp.LpProblem("gate_assignment", pulp.LpMinimize)
    F = list(FLIGHTS)

    # at[f, g] is 1 if flight f parks at gate g.
    at = {
        (f, g): pulp.LpVariable(f"at_{f}_{g}", cat="Binary") for f in F for g in GATES if fits(f, g)
    }

    # Passenger-minutes from the aircraft to the terminal.
    prob += pulp.lpSum(FLIGHTS[f][3] * GATES[g][1] * x for (f, g), x in at.items())

    # Every flight parks at exactly one place that fits it.
    for f in F:
        prob += pulp.lpSum(at[f, g] for g in GATES if fits(f, g)) == 1, f"park_{f}"

    # Two flights on the ground at once never share a gate. The remote stand has room for all.
    for i, f in enumerate(F):
        for k in F[i + 1 :]:
            if clash(f, k):
                for g in GATES:
                    if g != "remote" and fits(f, g) and fits(k, g):
                        prob += at[f, g] + at[k, g] <= 1, f"apart_{f}_{k}_{g}"
    return prob, at


def clock(minutes: int) -> str:
    return f"{6 + minutes // 60:02d}:{minutes % 60:02d}"


def main() -> None:
    prob, at = build_model()
    prob.solve(EinheitSolver(msg=False))
    assert pulp.LpStatus[prob.status] == "Optimal"

    gate_of = {f: g for (f, g), x in at.items() if x.value() > 0.5}
    print(f"{'flight':<8}{'aircraft':<10}{'on the ground':<16}{'passengers':>10}{'gate':>8}")
    for f, (arrive, leave, wide, people) in FLIGHTS.items():
        kind = "wide" if wide else "narrow"
        ground = f"{clock(arrive)}-{clock(leave)}"
        print(f"{f:<8}{kind:<10}{ground:<16}{people:>10}{gate_of[f]:>8}")
    print(f"passenger-minutes to the terminal: {round(pulp.value(prob.objective))}")

    # The example is also its own check: no two flights on the ground at once share a gate.
    for f in FLIGHTS:
        for k in FLIGHTS:
            if f < k and clash(f, k) and gate_of[f] == gate_of[k]:
                assert gate_of[f] == "remote", f"{f} and {k} share {gate_of[f]}"


if __name__ == "__main__":
    main()
