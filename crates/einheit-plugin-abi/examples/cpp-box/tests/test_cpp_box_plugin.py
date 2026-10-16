"""Run with the cpp-box plugin installed in the user plugin folder: Einheit loads it from there and
a solve selects it by name (`scripts/check-plugin-sdk.sh`)."""

from pathlib import Path

import einheit

MODELS = Path(__file__).resolve().parents[2] / "models"
MODEL = MODELS / "box.mps"


def test_the_installed_plugin_is_listed() -> None:
    plugin = next(p for p in einheit.plugins() if p.name == "cpp-box")
    assert plugin.backends == ("cpp-box.box",)
    assert plugin.dual_pricers == ("cpp-box.largest",)


def test_a_solve_selects_the_backend_by_name() -> None:
    lp = einheit.parse_mps(MODEL.read_text())
    sol = einheit.solve(lp, backend="cpp-box.box")
    assert sol.status == "optimal"
    assert sol.objective == -7.0
    # x3 has no cost: `tie` puts it at its lower bound by default, at its upper bound on request.
    assert sol.x == [1.0, 4.0, 2.0]
    tied = einheit.solve(lp, backend="cpp-box.box", plugin_settings={"cpp-box.box": {"tie": "upper"}})
    assert tied.x == [1.0, 4.0, 5.0]


def test_a_solve_selects_the_dual_pricer_by_name() -> None:
    lp = einheit.parse_mps((MODELS / "two-rows.mps").read_text())
    sol = einheit.solve(lp, dual_pricer="cpp-box.largest")
    assert sol.status == "optimal"
    assert sol.objective == -12.0
