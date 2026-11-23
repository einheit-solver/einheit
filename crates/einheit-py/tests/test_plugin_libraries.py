"""Plugins from Python: a plugin installed in the user plugin folder, and a solve selects its parts.

The library is ``einheit-plugin``'s fixture plugin, built here with cargo and copied into the
session's user plugin folder (``plugin_home.py``) as ``cargo einheit install`` puts it there.
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import einheit
import einheit._plugins
from plugin_home import PLUGINS, install

CRATES = Path(__file__).resolve().parents[2]
FIXTURE = CRATES / "einheit" / "tests" / "fixture-plugin"
TARGET = CRATES.parent / "target" / "plugin-fixture"

# max x + 2y over [0, 3] x [0, 5] with x + y <= 10: the fixture backend puts every column at its
# upper bound, so its point is (3, 5) and its objective 13.
BOX_MPS = """\
NAME          BOX
OBJSENSE
    MAX
ROWS
 N  obj
 L  cap
COLUMNS
    x         obj       1.0          cap       1.0
    y         obj       2.0          cap       1.0
RHS
    rhs       cap       10.0
BOUNDS
 UP bnd       x         3.0
 UP bnd       y         5.0
ENDATA
"""


def _library() -> Path:
    cargo = os.environ.get("CARGO", "cargo")
    _ = subprocess.run(
        [
            cargo,
            "build",
            "--quiet",
            "--offline",
            "--manifest-path",
            str(FIXTURE / "Cargo.toml"),
            "--target-dir",
            str(TARGET),
        ],
        check=True,
    )
    prefix, suffix = {"darwin": ("lib", ".dylib"), "win32": ("", ".dll")}.get(
        sys.platform, ("lib", ".so")
    )
    return TARGET / "debug" / f"{prefix}einheit_fixture_plugin{suffix}"


@contextmanager
def warnings_as_errors() -> Iterator[None]:
    """Fail on any warning raised inside the block."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


@pytest.fixture(scope="module")
def installed() -> Path:
    """The fixture library, installed in the user plugin folder as the plugin ``fixture``."""
    return install(_library(), "fixture")


def test_installed_plugins_are_listed(installed: Path) -> None:
    assert installed.exists()
    found = {p.name: p for p in einheit.plugins()}
    assert "einheit" in found
    fixture = found["fixture"]
    assert fixture.version == "0.1.0"
    assert fixture.backends == ("fixture.broken", "fixture.upper")
    assert fixture.observers == ("fixture.quiet",)
    assert fixture.controllers == ("fixture.stop",)
    items = {i.name: i for i in fixture.items}
    assert [s.key for s in items["fixture.stop"].settings] == ["stop_at"]
    upper = items["fixture.upper"]
    assert upper.kind == "lp-backend"
    assert [s.key for s in upper.settings] == ["mode"]
    assert upper.settings[0].choices == ("a", "b")


def test_a_backend_selected_by_name_solves(installed: Path) -> None:
    del installed
    sol = einheit.solve(einheit.parse_mps(BOX_MPS), backend="fixture.upper")
    assert sol.status == "optimal"
    assert sol.x == [3.0, 5.0]
    assert sol.objective == pytest.approx(13.0)
    assert sol.backend == "fixture.upper"
    assert sol.plugin == "fixture@0.1.0"


def test_the_builtin_simplex_reports_itself(installed: Path) -> None:
    del installed
    sol = einheit.solve(einheit.parse_mps(BOX_MPS))
    assert sol.backend == "simplex"
    assert sol.plugin.startswith("einheit@")


def test_settings_apply_to_one_call_only(installed: Path) -> None:
    del installed
    lp = einheit.parse_mps(BOX_MPS)
    stopped = einheit.solve(
        lp,
        backend="fixture.upper",
        controllers=["fixture.stop"],
        plugin_settings={"fixture.stop": {"stop_at": 1}},
    )
    assert stopped.stop_reason == "stopped"
    assert stopped.stopped_by == "fixture.stop"
    # The next call starts from the plugin's defaults again (stop_at = 1_000_000).
    again = einheit.solve(lp, backend="fixture.upper", controllers=["fixture.stop"])
    assert again.status == "optimal"


def test_unknown_names_and_bad_settings_raise_before_the_solve(installed: Path) -> None:
    del installed
    lp = einheit.parse_mps(BOX_MPS)
    with pytest.raises(ValueError, match="no backend is named `nope`"):
        _ = einheit.solve(lp, backend="nope")
    with pytest.raises(ValueError, match="no observer is named `loud`"):
        _ = einheit.solve(lp, observers=["loud"])
    with pytest.raises(ValueError, match="wants one of: a, b"):
        _ = einheit.solve(lp, plugin_settings={"fixture.upper": {"mode": "c"}})
    with pytest.raises(ValueError, match="has no setting `width`"):
        _ = einheit.solve(lp, plugin_settings={"fixture.upper": {"width": 2}})
    with pytest.raises(ValueError, match="no plugin item is named `fixture`"):
        _ = einheit.solve(lp, plugin_settings={"fixture": {"mode": "a"}})
    # A list is not a setting value; the call is wrong on purpose, to check the binding refuses it.
    with pytest.raises(TypeError, match="must be a bool, int, float or str"):
        _ = einheit.solve(lp, plugin_settings={"fixture.stop": {"stop_at": [1]}})  # pyright: ignore[reportArgumentType]


def test_a_backends_error_raises(installed: Path) -> None:
    del installed
    with pytest.raises(ValueError, match="the fixture backend always fails"):
        _ = einheit.solve(einheit.parse_mps(BOX_MPS), backend="fixture.broken")


def test_a_dual_pricer_is_selected_by_name() -> None:
    """einheit's own pricers are selectable by name, and the choice is the edge_weight one."""
    lp = einheit.parse_mps(BOX_MPS)
    by_name = einheit.solve(lp, dual_pricer="dantzig")
    by_option = einheit.solve(lp, edge_weight="dantzig")
    assert by_name.status == by_option.status == "optimal"
    assert by_name.objective == by_option.objective
    assert by_name.iterations == by_option.iterations


def test_a_dual_pricer_name_is_checked_before_the_solve() -> None:
    lp = einheit.parse_mps(BOX_MPS)
    with pytest.raises(ValueError, match="nope"):
        _ = einheit.solve(lp, dual_pricer="nope")
    with pytest.raises(ValueError, match="both choose the dual pricing rule"):
        _ = einheit.solve(lp, dual_pricer="dantzig", edge_weight="steepest")


def test_the_primal_pricer_and_ratio_test_are_selected_by_name() -> None:
    """einheit's own primal rules are selectable by name, and an unknown name is refused."""
    lp = einheit.parse_mps(BOX_MPS)
    default = einheit.solve(lp, driver="primal")
    by_name = einheit.solve(lp, driver="primal", primal_pricer="dantzig", ratio_test="standard")
    assert by_name.status == default.status == "optimal"
    assert by_name.objective == pytest.approx(default.objective)
    with pytest.raises(ValueError, match="nope"):
        _ = einheit.solve(lp, primal_pricer="nope")
    with pytest.raises(ValueError, match="nope"):
        _ = einheit.solve(lp, ratio_test="nope")


def test_a_solve_takes_no_python_callables() -> None:
    """Python selects plugins by name only: there is no callbacks argument and no Progress."""
    lp = einheit.parse_mps(BOX_MPS)
    with pytest.raises(TypeError, match="callbacks"):
        _ = einheit.solve(lp, callbacks=object())  # pyright: ignore[reportCallIssue]
    assert not hasattr(einheit, "Progress")


@pytest.fixture
def fresh_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give a test the loader's per-process state as it was, and put it back afterwards."""
    monkeypatch.setattr(einheit._plugins, "_tried", set(einheit._plugins._tried))
    monkeypatch.setattr(einheit._plugins, "_disabled", einheit._plugins._disabled)
    monkeypatch.setattr(einheit._plugins, "_discover", einheit._plugins._discover)
    monkeypatch.setattr(einheit._plugins, "_project_checked", False)


def test_a_broken_installed_library_warns_and_fails_only_when_named(
    installed: Path, fresh_loader: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del installed, fresh_loader
    suffix = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
    junk = PLUGINS / "broken-source" / f"libbroken{suffix}"
    junk.parent.mkdir(parents=True, exist_ok=True)
    _ = junk.write_bytes(b"\x00" * 64)
    broken = install(junk, "broken")
    junk.unlink()
    junk.parent.rmdir()
    monkeypatch.setattr(einheit._plugins, "_tried", set(einheit._plugins._tried) - {str(broken)})
    try:
        # Selecting the fixture by name loads it alone: the broken neighbour costs nothing.
        with warnings_as_errors():
            _ = einheit.solve(einheit.parse_mps(BOX_MPS), backend="fixture.upper")
        # Selecting the broken plugin by name raises.
        with pytest.raises(einheit.PluginError, match="broken"):
            _ = einheit.solve(einheit.parse_mps(BOX_MPS), backend="broken.fast")
        # A listing loads everything; the broken library is skipped with a warning, once.
        monkeypatch.setattr(
            einheit._plugins, "_tried", set(einheit._plugins._tried) - {str(broken)}
        )
        with pytest.warns(einheit.PluginWarning, match="broken"):
            names = {p.name for p in einheit.plugins()}
        assert "fixture" in names
    finally:
        broken.unlink()
        broken.parent.rmdir()


def test_configure_plugins_leaves_installed_plugins_out(fresh_loader: None) -> None:
    del fresh_loader
    library = install(_library(), "quiet-copy")
    try:
        einheit.configure_plugins(disable=["quiet-copy"])
        einheit._plugins.load_installed(["quiet-copy.x"])
        assert str(library) not in einheit._plugins._tried
        einheit.configure_plugins(disable=[], discover=False)
        einheit._plugins.load_installed(["quiet-copy.x"])
        assert str(library) not in einheit._plugins._tried
    finally:
        library.unlink()
        library.parent.rmdir()


def test_the_project_files_plugin_list_is_checked(
    installed: Path, fresh_loader: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del installed, fresh_loader
    monkeypatch.chdir(tmp_path)
    _ = (tmp_path / "einheit.toml").write_text('[plugins]\nrequire = { fixture = "0.2" }\n')
    with pytest.raises(einheit.PluginError, match=r"the installed one is 0\.1\.0"):
        _ = einheit.solve(einheit.parse_mps(BOX_MPS), backend="fixture.upper")
    monkeypatch.setattr(einheit._plugins, "_project_checked", False)
    _ = (tmp_path / "einheit.toml").write_text('[plugins]\nrequire = { absent-plugin = "1" }\n')
    with pytest.raises(einheit.PluginError, match=r"`absent-plugin` \^1, which is not installed"):
        _ = einheit.plugins()
    monkeypatch.setattr(einheit._plugins, "_project_checked", False)
    # Its solver settings are never read: an LP setting Python does not know is no error.
    _ = (tmp_path / "einheit.toml").write_text(
        '[plugins]\nrequire = { fixture = "0.1" }\n[lp]\nuse = "acme.fast"\n'
    )
    sol = einheit.solve(einheit.parse_mps(BOX_MPS), backend="fixture.upper")
    assert sol.backend == "fixture.upper"


def test_load_plugin_loads_a_library_by_path(installed: Path, tmp_path: Path) -> None:
    assert einheit.load_plugin(installed) == ("fixture", "0.1.0")
    junk = tmp_path / "not-a-plugin.so"
    _ = junk.write_bytes(b"\x00" * 64)
    with pytest.raises(einheit.PluginError):
        _ = einheit.load_plugin(junk)
