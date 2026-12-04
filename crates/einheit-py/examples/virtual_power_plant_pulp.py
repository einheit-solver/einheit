"""A virtual power plant, modelled in PuLP: a solar roof, a home battery and a heat pump have sold
their combined output for each hour of an evening. The model decides what the battery and the
heat pump do in each hour, so the fleet delivers what it sold at the lowest cost: the power bought
to fill a gap and the wear on the battery.

Run it:

    uv run python examples/virtual_power_plant_pulp.py

The documentation page that embeds this file is at
https://docs.einheit.tech/guides/modeling/virtual-power-plant/.
"""

from __future__ import annotations

import warnings

import pulp

import einheit
from einheit.pulp import EinheitSolver

warnings.filterwarnings("ignore", category=einheit.PreviewWarning)

HOURS = [16, 17, 18, 19, 20, 21, 22, 23]
# What the fleet sold for each hour, and what the solar roof makes, in kW.
SOLD = {16: 3, 17: 5, 18: 8, 19: 8, 20: 6, 21: 4, 22: 2, 23: 0}
SOLAR = {16: 7, 17: 5, 18: 3, 19: 1, 20: 0, 21: 0, 22: 0, 23: 0}
# What one kWh bought on the market to fill a gap costs, in euros.
PRICE = {16: 0.20, 17: 0.24, 18: 0.32, 19: 0.38, 20: 0.34, 21: 0.28, 22: 0.22, 23: 0.18}

# The battery: it holds 10 kWh, charges or discharges at up to 4 kW, holds 5 kWh at 16:00, stores
# 0.9 of each kWh it charges, and wears by 0.02 euros for each kWh it discharges.
CAPACITY, BATTERY_KW, START, EFFICIENCY, WEAR = 10, 4, 5, 0.9, 0.02
# The heat pump: while it is on it draws between 1.5 and 3 kW, and its house needs 9 kWh of
# electricity for heat this evening.
LOW_KW, HIGH_KW, HEAT_KWH = 1.5, 3, 9


def build_model() -> tuple[pulp.LpProblem, dict]:
    prob = pulp.LpProblem("virtual_power_plant", pulp.LpMinimize)
    T = HOURS

    charge = {t: pulp.LpVariable(f"charge_{t}", 0, BATTERY_KW) for t in T}
    discharge = {t: pulp.LpVariable(f"discharge_{t}", 0, BATTERY_KW) for t in T}
    charging = {t: pulp.LpVariable(f"charging_{t}", cat="Binary") for t in T}
    stored = {t: pulp.LpVariable(f"stored_{t}", 0, CAPACITY) for t in T}
    on = {t: pulp.LpVariable(f"on_{t}", cat="Binary") for t in T}
    heat = {t: pulp.LpVariable(f"heat_{t}", 0, HIGH_KW) for t in T}
    buy = {t: pulp.LpVariable(f"buy_{t}", lowBound=0) for t in T}
    curtail = {t: pulp.LpVariable(f"curtail_{t}", 0, SOLAR[t]) for t in T}

    prob += pulp.lpSum(PRICE[t] * buy[t] + WEAR * discharge[t] for t in T)

    for i, t in enumerate(T):
        # The fleet delivers what it sold: the solar it keeps, plus what the battery discharges,
        # less what it charges and what the heat pump draws, plus what is bought.
        prob += (
            SOLAR[t] - curtail[t] + discharge[t] - charge[t] - heat[t] + buy[t] == SOLD[t],
            f"deliver_{t}",
        )
        # What the battery holds at the end of the hour.
        before = START if i == 0 else stored[T[i - 1]]
        prob += stored[t] == before + EFFICIENCY * charge[t] - discharge[t], f"stored_{t}"
        # It charges or discharges in an hour, not both.
        prob += charge[t] <= BATTERY_KW * charging[t], f"charging_{t}"
        prob += discharge[t] <= BATTERY_KW * (1 - charging[t]), f"discharging_{t}"
        # The heat pump draws at least its lowest power while it is on, and nothing while off.
        prob += heat[t] >= LOW_KW * on[t], f"low_{t}"
        prob += heat[t] <= HIGH_KW * on[t], f"high_{t}"

    prob += pulp.lpSum(heat.values()) >= HEAT_KWH, "warm_house"
    return prob, {"charge": charge, "discharge": discharge, "heat": heat, "buy": buy}


def main() -> None:
    prob, v = build_model()
    prob.solve(EinheitSolver(msg=False))
    assert pulp.LpStatus[prob.status] == "Optimal"

    def kw(x: pulp.LpVariable) -> float:
        # Rounded to two places to drop the solver's floating-point noise; `+ 0.0` turns a
        # -0.0 into 0.0, so it prints without a sign.
        return round(x.value(), 2) + 0.0

    print(f"{'hour':<6}{'sold':>6}{'solar':>7}{'battery':>9}{'heat pump':>11}{'bought':>8}")
    for t in HOURS:
        battery = kw(v["discharge"][t]) - kw(v["charge"][t]) + 0.0
        heat = 0.0 - kw(v["heat"][t])
        print(
            f"{t:02d}:00{SOLD[t]:>6}{SOLAR[t]:>7}{battery:>9.2f}{heat:>11.2f}{kw(v['buy'][t]):>8.2f}"
        )
    print(f"cost: {pulp.value(prob.objective):.2f} euros")

    # The example is also its own check: the house got the heat it needs.
    assert sum(v["heat"][t].value() for t in HOURS) >= HEAT_KWH - 1e-6


if __name__ == "__main__":
    main()
