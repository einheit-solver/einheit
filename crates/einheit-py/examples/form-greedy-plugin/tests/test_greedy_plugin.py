"""Run with the greedy plugin installed in the user plugin folder: einheit.form loads it from there
and a model names its oracle by string (``scripts/check-einheit-form-plugin-folder.sh``)."""

from __future__ import annotations

from einheit.form.library import Knapsack
from einheit.form.registry import algorithms, plugins
from einheit.form.solve import solve_structure
from einheit.form.structure import Algorithm


class GreedyOnly(Knapsack):
    """Knapsack whose only resolvable oracle is the plugin's: einheit's own asks for a release that
    does not exist."""

    dp = Algorithm("einheit.knapsack_dp", version=">=99")
    greedy = Algorithm("greedy.knapsack")


# By value per weight greedy takes a (2), finds no room for b (1.75), and takes c (1.5): 9. The
# optimum is b and c, 10. Greedy's answer is feasible, so it is used, but it is not a proof.
DATA = {
    "items": ["a", "b", "c"],
    "value": {"a": 6, "b": 7, "c": 3},
    "weight": {"a": 3, "b": 4, "c": 2},
    "capacity": 6,
}


def test_the_installed_plugin_is_listed() -> None:
    found = {a.id: a for a in algorithms()}
    assert (found["greedy.knapsack"].kind, found["greedy.knapsack"].version) == ("oracle", "0.1.0")
    assert "greedy" in {p.name for p in plugins()}


def test_a_model_names_the_plugins_oracle() -> None:
    result = solve_structure(GreedyOnly, DATA)
    assert result.realization == {"s": "greedy.knapsack"}
    assert result.status == "feasible"
    assert result.objective == 9.0
    (ran,) = result.ran
    assert (ran.id, ran.version, ran.builtin) == ("greedy.knapsack", "0.1.0", False)
