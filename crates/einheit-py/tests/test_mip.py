"""MIP solves from Python: a model with integer columns is solved by branch and bound.

Covers the dispatch (``relax=True`` solves the relaxation), the MIP fields of ``Solution``, the
arguments each kind of solve refuses, the ``PreviewWarning``, and the search's components chosen
by name — einheit's own, and a plugin's lazy-constraint check (``einheit-mip``'s TSP test
plugin, built here with cargo and installed through an entry point).
"""

from __future__ import annotations

import itertools
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

import einheit
import einheit._plugins
from plugin_home import install

CRATES = Path(__file__).resolve().parents[2]
TSP_PLUGIN = CRATES / "einheit" / "tests" / "tsp-plugin"
TARGET = CRATES.parent / "target" / "tsp-plugin"

# min -3x - 2y  s.t.  3x + 4y <= 6,  x, y in {0, 1}.
# Relaxation -4.5 at (1, 3/4); integer optimum -3 at (1, 0).
INTEGER_MPS = """\
NAME          INTG
ROWS
 N  COST
 L  CAP
COLUMNS
    M1        'MARKER'                 'INTORG'
    X         COST          -3.0       CAP           3.0
    Y         COST          -2.0       CAP           4.0
    M2        'MARKER'                 'INTEND'
RHS
    R         CAP            6.0
BOUNDS
 UP B         X              1.0
 UP B         Y              1.0
ENDATA
"""

# A binary knapsack with 14 items: enough nodes that a node limit of 1 stops it.
KNAPSACK_WEIGHTS = [23, 31, 29, 44, 53, 38, 63, 85, 89, 82, 41, 37, 57, 61]
KNAPSACK_VALUES = [92, 57, 49, 68, 60, 43, 67, 84, 87, 72, 51, 45, 66, 70]
KNAPSACK_CAPACITY = 265


def _knapsack_mps() -> str:
    cols = [
        f"    X{j}        PROFIT        {-v}       CAP           {w}"
        for j, (w, v) in enumerate(zip(KNAPSACK_WEIGHTS, KNAPSACK_VALUES, strict=True))
    ]
    bounds = [f" UP B         X{j}              1.0" for j in range(len(KNAPSACK_WEIGHTS))]
    return "\n".join(
        [
            "NAME          KNAP",
            "ROWS",
            " N  PROFIT",
            " L  CAP",
            "COLUMNS",
            "    M1        'MARKER'                 'INTORG'",
            *cols,
            "    M2        'MARKER'                 'INTEND'",
            "RHS",
            f"    R         CAP            {KNAPSACK_CAPACITY}",
            "BOUNDS",
            *bounds,
            "ENDATA",
            "",
        ]
    )


def _knapsack_optimum() -> int:
    best = 0
    n = len(KNAPSACK_WEIGHTS)
    for mask in range(1 << n):
        w = sum(KNAPSACK_WEIGHTS[j] for j in range(n) if mask >> j & 1)
        if w <= KNAPSACK_CAPACITY:
            best = max(best, sum(KNAPSACK_VALUES[j] for j in range(n) if mask >> j & 1))
    return best


@pytest.fixture(autouse=True)
def _keep_the_loader_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore which installed libraries the loader has tried after each test, so a later test
    module that installs a plugin (``test_plugin_libraries``) still loads its own."""
    monkeypatch.setattr(einheit._plugins, "_tried", set(einheit._plugins._tried))


def _quiet() -> pytest.MarkDecorator:
    return pytest.mark.filterwarnings("ignore::einheit.PreviewWarning")


@_quiet()
def test_an_integer_model_is_solved_by_branch_and_bound() -> None:
    lp = einheit.parse_mps(INTEGER_MPS)
    assert lp.has_integer_vars

    sol = einheit.solve(lp, workers=1)

    assert sol.status == "optimal"
    assert sol.is_optimal
    assert sol.objective == pytest.approx(-3.0)
    assert sol.x == pytest.approx([1.0, 0.0])
    assert sol.nodes is not None and sol.nodes >= 1
    assert sol.dual_bound == pytest.approx(-3.0)
    assert sol.gap == 0.0
    assert sol.stop_reason == "concluded"
    assert sol.basis == []


@_quiet()
def test_the_builder_declares_integer_columns() -> None:
    # The INTEGER_MPS model, built in code: -3 by branch and bound, -4.5 relaxed.
    b = einheit.ModelBuilder("intg")
    x = b.add_var("X", -3.0, 0.0, 1.0, integer=True)
    y = b.add_var("Y", -2.0, 0.0, 1.0, integer=True)
    b.add_constraint("CAP", [(x, 3.0), (y, 4.0)], -math.inf, 6.0)
    lp = b.build()
    assert lp.has_integer_vars

    assert einheit.solve(lp, workers=1).objective == pytest.approx(-3.0)
    assert einheit.solve(lp, relax=True).objective == pytest.approx(-4.5)
    # The builder starts over after build: no integer column carries into the next model.
    _ = b.add_var("Z", 1.0, 0.0, 1.0)
    assert not b.build().has_integer_vars


def test_relax_solves_the_continuous_relaxation() -> None:
    lp = einheit.parse_mps(INTEGER_MPS)

    sol = einheit.solve(lp, relax=True)

    assert sol.status == "optimal"
    assert sol.objective == pytest.approx(-4.5)
    assert (sol.nodes, sol.dual_bound, sol.gap) == (None, None, None)


def test_an_lp_solve_has_no_mip_fields() -> None:
    lp = einheit.parse_mps(INTEGER_MPS.replace("'INTORG'", "'INTEND'"))
    assert not lp.has_integer_vars

    sol = einheit.solve(lp)

    assert (sol.nodes, sol.dual_bound, sol.gap) == (None, None, None)


@_quiet()
def test_the_search_matches_enumeration() -> None:
    lp = einheit.parse_mps(_knapsack_mps())

    sol = einheit.solve(lp, workers=1)

    assert sol.status == "optimal"
    assert -sol.objective == pytest.approx(_knapsack_optimum())
    assert all(v in (0.0, 1.0) for v in sol.x)


@_quiet()
def test_a_node_limit_stops_with_the_best_incumbent() -> None:
    lp = einheit.parse_mps(_knapsack_mps())

    sol = einheit.solve(lp, node_limit=1, workers=1, heuristics=[], separators=[])

    assert sol.status == "node_limit"
    assert sol.stop_reason == "node_limit"
    assert sol.nodes is not None and sol.gap is not None and sol.dual_bound is not None
    assert sol.gap > 0.0
    if sol.x:
        # An incumbent is reported, and it is feasible.
        assert sum(w * x for w, x in zip(KNAPSACK_WEIGHTS, sol.x, strict=True)) <= (
            KNAPSACK_CAPACITY
        )
    else:
        assert math.isnan(sol.objective)


@_quiet()
@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iters": 10},
        {"driver": "primal"},
        {"edge_weight": "dantzig"},
        {"dual_pricer": "devex"},
        {"backend": "simplex"},
    ],
)
def test_lp_arguments_are_refused_on_a_mip(kwargs: dict[str, object]) -> None:
    lp = einheit.parse_mps(INTEGER_MPS)
    name = next(iter(kwargs))
    with pytest.raises(ValueError, match=f"{name} is a setting of the LP solve.*relax=True"):
        _ = einheit.solve(lp, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"node_limit": 5},
        {"mip_gap": 0.1},
        {"workers": 2},
        {"racers": 2},
        {"heuristic_workers": 1},
        {"jumpers": 1},
        {"brancher": "pseudocost"},
        {"heuristics": ["pump"]},
        {"separators": ["gmi"]},
        {"lazy": ["tsp.subtours"]},
    ],
)
def test_mip_arguments_are_refused_on_an_lp_solve(kwargs: dict[str, object]) -> None:
    lp = einheit.parse_mps(INTEGER_MPS)
    name = next(iter(kwargs))
    with pytest.raises(ValueError, match=f"{name} is a setting of the MIP solve"):
        _ = einheit.solve(lp, relax=True, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue]


@_quiet()
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mip_gap": 1.0}, "mip_gap"),
        ({"workers": 0}, "workers"),
        ({"racers": 0}, "racers"),
        ({"racers": 1.5}, "racers"),
        ({"jumpers": "many"}, "jumpers"),
        ({"workers": 8, "racers": 6, "heuristic_workers": 3}, "do not sum to the 8 workers"),
        ({"time_limit": 0.0}, "time_limit"),
        ({"brancher": "nope"}, "mip.branching.use"),
        ({"separators": ["nope"]}, "mip.cuts"),
        ({"plugin_settings": {"pseudocost": {"table": "racer"}}}, "no strategy selects"),
        ({"plugin_settings": {"reliability": {"nope": 1}}}, "nope"),
    ],
)
def test_bad_mip_arguments_raise_before_the_search(kwargs: dict[str, object], match: str) -> None:
    lp = einheit.parse_mps(INTEGER_MPS)
    with pytest.raises(ValueError, match=match):
        _ = einheit.solve(lp, **kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue]


@_quiet()
@pytest.mark.parametrize("brancher", ["most-fractional", "pseudocost", "reliability"])
def test_einheits_own_components_are_selected_by_name(brancher: str) -> None:
    lp = einheit.parse_mps(_knapsack_mps())
    settings: dict[str, dict[str, bool | int | float | str]] | None = (
        {"pseudocost": {"table": "racer"}} if brancher == "pseudocost" else None
    )

    sol = einheit.solve(
        lp,
        workers=1,
        brancher=brancher,
        heuristics=["fix_propagate", "pump"],
        separators=["gmi", "cmir"],
        plugin_settings=settings,
    )

    assert sol.status == "optimal"
    assert -sol.objective == pytest.approx(_knapsack_optimum())


@_quiet()
def test_the_same_search_is_the_same_at_one_racer() -> None:
    # One racer is deterministic, so two solves agree on the node count: the setting reaches
    # the search and nothing in the binding varies it.
    lp = einheit.parse_mps(_knapsack_mps())
    a = einheit.solve(lp, workers=1)
    b = einheit.solve(lp, workers=1)
    assert (a.nodes, a.iterations) == (b.nodes, b.iterations)


def test_the_preview_warning_is_issued_once_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(einheit._plugins, "_preview_warned", False)
    lp = einheit.parse_mps(INTEGER_MPS)

    with warnings.catch_warnings(record=True) as relaxed:
        warnings.simplefilter("always")
        _ = einheit.solve(lp, relax=True)
    assert not [w for w in relaxed if issubclass(w.category, einheit.PreviewWarning)]

    with pytest.warns(einheit.PreviewWarning, match="MILP is a preview"):
        _ = einheit.solve(lp, workers=1)

    with warnings.catch_warnings(record=True) as again:
        warnings.simplefilter("always")
        _ = einheit.solve(lp, workers=1)
    assert not [w for w in again if issubclass(w.category, einheit.PreviewWarning)]


def test_the_preview_warning_is_a_filterable_user_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert issubclass(einheit.PreviewWarning, UserWarning)
    assert "PreviewWarning" in einheit.__all__
    monkeypatch.setattr(einheit._plugins, "_preview_warned", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=einheit.PreviewWarning)
        sol = einheit.solve(einheit.parse_mps(INTEGER_MPS), workers=1)
    assert sol.is_optimal


# --- A plugin's lazy-constraint check, selected by name. ---------------------------------------


def _tsp_library() -> Path:
    cargo = os.environ.get("CARGO", "cargo")
    _ = subprocess.run(
        [
            cargo,
            "build",
            "--quiet",
            "--offline",
            "--manifest-path",
            str(TSP_PLUGIN / "Cargo.toml"),
            "--target-dir",
            str(TARGET),
        ],
        check=True,
    )
    prefix, suffix = {"darwin": ("lib", ".dylib"), "win32": ("", ".dll")}.get(
        sys.platform, ("lib", ".so")
    )
    return TARGET / "debug" / f"{prefix}einheit_tsp_plugin{suffix}"


@pytest.fixture
def tsp_installed() -> Path:
    """The TSP plugin library, installed in the user plugin folder as the plugin ``tsp``."""
    return install(_tsp_library(), "tsp")


# Seven cities in two clusters 100 apart: the cheapest 2-matching is a cycle in each cluster, so
# a tour must pay for two long edges that only the subtour rows force.
CITIES = [(0, 0), (4, 0), (2, 3), (100, 0), (104, 0), (104, 4), (100, 4)]


def _dist(a: int, b: int) -> float:
    (x1, y1), (x2, y2) = CITIES[a], CITIES[b]
    return float(round(math.hypot(x1 - x2, y1 - y2)))


def _tsp_mps() -> str:
    """A symmetric TSP as a 2-matching: a binary column per edge and a degree row per city."""
    n = len(CITIES)
    rows = [f" E  DEG{c}" for c in range(n)]
    cols: list[str] = []
    bounds: list[str] = []
    for i, j in itertools.combinations(range(n), 2):
        name = f"X{i}_{j}"
        cols.append(f"    {name}  COST  {_dist(i, j)}  DEG{i}  1.0")
        cols.append(f"    {name}  DEG{j}  1.0")
        bounds.append(f" UP B  {name}  1.0")
    rhs = [f"    R  DEG{c}  2.0" for c in range(n)]
    return "\n".join(
        [
            "NAME TSP",
            "ROWS",
            " N  COST",
            *rows,
            "COLUMNS",
            "    M1 'MARKER' 'INTORG'",
            *cols,
            "    M2 'MARKER' 'INTEND'",
            "RHS",
            *rhs,
            "BOUNDS",
            *bounds,
            "ENDATA",
            "",
        ]
    )


def _shortest_tour() -> float:
    n = len(CITIES)
    best = math.inf
    for perm in itertools.permutations(range(1, n)):
        tour = (0, *perm, 0)
        best = min(best, sum(_dist(a, b) for a, b in itertools.pairwise(tour)))
    return best


@_quiet()
def test_a_plugins_lazy_check_is_selected_by_name(tsp_installed: Path) -> None:
    _ = tsp_installed
    lp = einheit.parse_mps(_tsp_mps())
    tour = _shortest_tour()

    # Without the check, the degree rows admit the two subtours, far below the tour's cost.
    matching = einheit.solve(lp, workers=1)
    assert matching.is_optimal
    assert matching.objective < tour - 100

    sol = einheit.solve(lp, workers=1, lazy=["tsp.subtours"])

    assert sol.status == "optimal"
    assert sol.objective == pytest.approx(tour)
    found = {p.name: p for p in einheit.plugins()}
    assert found["tsp"].lazy == ("tsp.subtours",)
