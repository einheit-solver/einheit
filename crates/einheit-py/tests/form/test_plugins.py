"""Plugins from Python: a plugin installed in the user plugin folder, and a model names its
algorithm by string.

The library is the core's fixture plugin, ``acme``, built here with cargo and copied into the
session's user plugin folder (``plugin_home.py``) as ``cargo einheit install`` puts it there.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from einheit.form.errors import PluginError
from einheit.form.library import Knapsack
from einheit.form.registry import algorithms, load, load_installed, plugins
from einheit.form.solve import solve_structure
from einheit.form.structure import Algorithm
from plugin_home import install

CRATES = Path(__file__).resolve().parents[3]
FIXTURE = CRATES / "einheit" / "tests" / "form" / "fixture-plugin"
TARGET = CRATES.parent / "target" / "form-plugin-fixture"


class AcmeKnapsack(Knapsack):
    """Knapsack whose second oracle is the plugin's."""

    acme = Algorithm("acme.knapsack_dp")


class OnlyAcme(Knapsack):
    """Knapsack whose only resolvable oracle is the plugin's: einheit's own asks for a release
    that does not exist."""

    dp = Algorithm("einheit.knapsack_dp", version=">=99")
    acme = Algorithm("acme.knapsack_dp")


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
    return TARGET / "debug" / f"{prefix}einheit_form_fixture_plugin{suffix}"


@pytest.fixture(scope="module")
def installed() -> Path:
    """The fixture library, installed in the user plugin folder as the plugin ``acme``."""
    library = install(_library(), "acme")
    # A solve earlier in this process loaded what was installed then; this loads what was
    # installed since.
    _ = load_installed()
    return library


def test_an_installed_plugin_is_loaded_and_listed(installed: Path) -> None:
    loaded = {p.name: p for p in plugins()}
    assert loaded["acme"].version == "0.1.0"
    assert Path(loaded["acme"].path).resolve() == installed.resolve()
    found = {a.id: a for a in algorithms()}
    assert (found["acme.knapsack_dp"].kind, found["acme.knapsack_dp"].version) == (
        "oracle",
        "0.1.0",
    )
    assert "einheit.knapsack_dp" in found


def test_a_plugins_oracle_answers_but_never_proves(installed: Path) -> None:
    del installed
    data = {"items": ["a", "b", "c", "d"], "value": {"a": 6, "b": 5, "c": 4, "d": 3}}
    data |= {"weight": {"a": 4, "b": 3, "c": 2, "d": 2}, "capacity": 6}
    result = solve_structure(OnlyAcme, data)
    # It declares itself exact; only einheit's own oracles prove.
    assert result.status == "feasible"
    assert result.objective == pytest.approx(10.0)
    assert result.realization == {"s": "acme.knapsack_dp"}
    (ran,) = result.ran
    assert (ran.id, ran.version, ran.builtin) == ("acme.knapsack_dp", "0.1.0", False)
    # Beside einheit's own, the first oracle that resolves is einheit's, and it proves.
    proven = solve_structure(AcmeKnapsack, data)
    assert (proven.status, proven.realization) == ("optimal", {"s": "einheit.knapsack_dp"})


def test_loading_the_same_library_again_returns_its_plugin(installed: Path) -> None:
    before = plugins()
    again = load(installed)
    assert (again.name, again.version) == ("acme", "0.1.0")
    assert plugins() == before


def test_a_file_that_is_not_a_plugin_is_refused(tmp_path: Path) -> None:
    junk = tmp_path / "not-a-plugin.so"
    _ = junk.write_bytes(b"\x00" * 64)
    with pytest.raises(PluginError):
        _ = load(junk)
