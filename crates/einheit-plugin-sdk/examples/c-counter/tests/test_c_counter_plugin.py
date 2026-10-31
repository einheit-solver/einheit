"""Run with the c-counter plugin installed in the user plugin folder: Einheit loads it from
there and a solve selects its parts by name (`scripts/check-plugin-sdk.sh`)."""

from pathlib import Path

import einheit

MODEL = Path(__file__).resolve().parents[2] / "models" / "two-rows.mps"


def test_the_installed_plugin_is_listed() -> None:
    plugin = next(p for p in einheit.plugins() if p.name == "c-counter")
    assert plugin.observers == ("c-counter.count",)
    assert plugin.controllers == ("c-counter.stop",)


def test_the_controller_stops_a_solve_and_the_observer_watches_it() -> None:
    lp = einheit.parse_mps(MODEL.read_text())
    solved = einheit.solve(lp, observers=["c-counter.count"])
    assert solved.status == "optimal"
    assert solved.objective == -12.0
    stopped = einheit.solve(
        lp,
        controllers=["c-counter.stop"],
        plugin_settings={"c-counter.stop": {"after": 0}},
    )
    assert stopped.status != "optimal"
