"""Versioned references and the solve log.

A reference may require a version. One the registry cannot meet degrades exactly like one it
cannot resolve, and the solve log records the release that ran. The requirement grammar itself is
the core's (``algorithms::registry::tests``).
"""

from __future__ import annotations

import random

import pytest

from einheit import solve
from einheit.form import Model, SchemaError, problem
from einheit.form.library import Knapsack
from einheit.form.registry import algorithms, check_requirement
from einheit.form.solve import solve_structure
from einheit.form.structure import Algorithm

# ---------------------------------------------------------------------- versions (phase 2) --


@pytest.mark.parametrize("requirement", ["*", "1", ">=1.2, <2", "^0.3", "~1.2", "!=1.0.0"])
def test_a_version_requirement_is_semver_like(requirement: str) -> None:
    check_requirement(requirement)


@pytest.mark.parametrize("requirement", ["about 1", ">=x", "1.2.3.4"])
def test_a_requirement_that_does_not_parse_is_refused(requirement: str) -> None:
    with pytest.raises(SchemaError, match="version"):
        check_requirement(requirement)


def test_a_malformed_requirement_is_refused_where_it_is_written() -> None:
    with pytest.raises(SchemaError, match="version clause"):

        class Broken(Knapsack):  # pyright: ignore[reportUnusedClass]
            dp = Algorithm("einheit.knapsack_dp", version="about 1")


class NewerDP(Knapsack):
    """Knapsack asking for a release of its dynamic program that the registry does not have."""

    dp = Algorithm("einheit.knapsack_dp", version=">=2")


def test_an_unmet_version_degrades_like_an_unresolvable_reference() -> None:
    data = Knapsack.sample(random.Random(1))
    result = solve_structure(NewerDP, data)
    assert result.realization == {"s": "mip"}
    assert any("at a version meeting >=2" in n for n in result.notes)
    assert solve_structure(Knapsack, data).objective == pytest.approx(result.objective)


def test_the_solve_log_records_the_release_that_ran() -> None:
    data = Knapsack.sample(random.Random(2))
    result = solve_structure(Knapsack, data)
    (ran,) = result.ran
    # einheit's own algorithms are items of the plugin einheit: their version is its release's.
    versions = {a.id: a.version for a in algorithms()}
    assert (ran.id, ran.version, ran.builtin) == (
        "einheit.knapsack_dp",
        versions["einheit.knapsack_dp"],
        True,
    )
    assert len(ran.content_hash) == 64
    m = Model()
    k = m.add(Knapsack(), name="k")
    m.maximize(k.total)
    cut = solve(problem(m, {f"k.{key}": v for key, v in data.items()}))
    assert [r.id for r in cut.ran] == ["einheit.knapsack_cover"]
    again = solve_structure(Knapsack, data)
    assert again.ran == result.ran  # the same release hashes the same
