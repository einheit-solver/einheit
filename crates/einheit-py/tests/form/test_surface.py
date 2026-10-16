"""The Python surface: notebook display, the core's stub, and the exception types a user
meets."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

import einheit.form
from einheit.form import Model, _core, errors
from einheit.form.library import Knapsack
from einheit.form.registry import check_requirement, load
from einheit.form.solve import solve_structure
from einheit.form.verify import verify_realizations

DATA = {
    "items": ["a", "b", "c"],
    "value": {"a": 6, "b": 7, "c": 3},
    "weight": {"a": 3, "b": 4, "c": 2},
    "capacity": 6,
}


def _knapsack() -> Model:
    m = Model("packing")
    k = m.add(Knapsack(), name="k")
    m.maximize(k.total)
    return m


# ---------------------------------------------------------------------- display --------------


def test_a_model_shows_its_name_and_its_data_demand() -> None:
    m = _knapsack()
    shown = m._repr_html_()  # pyright: ignore[reportPrivateUsage]
    assert "Model &#x27;packing&#x27;" in shown
    assert "k.items" in shown and "k.value" in shown
    assert repr(m) == "Model('packing', 2 statement(s))"
    assert "k.capacity" in m.demand()._repr_html_()  # pyright: ignore[reportPrivateUsage]


def test_a_report_shows_every_gap_escaped() -> None:
    m = _knapsack()
    data = {f"k.{key}": value for key, value in DATA.items()}
    data["k.value"] = {"a": 6, "<b>": 7}
    report = m.check_data(data)
    assert not report.ok
    shown = report._repr_html_()  # pyright: ignore[reportPrivateUsage]
    assert "does not bind" in shown
    assert "&lt;b&gt;" in shown and "<b>b" not in shown
    clean = m.check_data({f"k.{key}": value for key, value in DATA.items()})
    assert "the data binds" in clean._repr_html_()  # pyright: ignore[reportPrivateUsage]


def test_a_bind_a_flat_model_and_a_solution_show_what_they_hold() -> None:
    m = _knapsack()
    bound = m.bind({f"k.{key}": value for key, value in DATA.items()})
    shown = bound._repr_html_()  # pyright: ignore[reportPrivateUsage]
    assert "Bound model" in shown and "k" in shown
    flat = bound.flat._repr_html_()  # pyright: ignore[reportPrivateUsage]
    assert f"{bound.flat.num_cols} column(s)" in flat and "k.pick[a]" in flat
    solution = solve_structure(Knapsack, DATA)
    shown = solution._repr_html_()  # pyright: ignore[reportPrivateUsage]
    assert "optimal, objective 10" in shown
    assert "einheit.knapsack_dp" in shown


def test_a_verification_report_shows_its_summary() -> None:
    report = verify_realizations(Knapsack, Knapsack.sample, samples=1, directions=1, seed=1)
    shown = report._repr_html_()  # pyright: ignore[reportPrivateUsage]
    assert "Projection contract of Knapsack" in shown
    assert "the projections agree" in shown


# ---------------------------------------------------------------------- the stub ------------

STUB = Path(einheit.form.__file__).with_name("_core.pyi")


def _stub_names() -> tuple[set[str], dict[str, set[str]]]:
    """Top-level classes and functions the stub declares, and each class's members."""
    tree = ast.parse(STUB.read_text())
    top: set[str] = set()
    members: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = {ast.unparse(b) for b in node.bases}
            if "TypedDict" in bases:
                continue
            top.add(node.name)
            members[node.name] = {
                item.name
                for item in node.body
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
            }
        elif isinstance(node, ast.FunctionDef):
            top.add(node.name)
    return top, members


def test_the_stub_declares_exactly_what_the_core_exports() -> None:
    top, members = _stub_names()
    runtime = {
        name
        for name, value in vars(_core).items()
        if not name.startswith("__") and (inspect.isclass(value) or callable(value))
    }
    assert runtime == top, (
        f"in the core, not the stub: {sorted(runtime - top)}; "
        f"in the stub, not the core: {sorted(top - runtime)}"
    )
    for name, declared in members.items():
        cls: type = getattr(_core, name)
        own = set(dir(cls)) - set(dir(object))
        missing = {m for m in own if not m.startswith("__") and m not in declared}
        assert not missing, f"_core.{name} has {sorted(missing)} the stub does not declare"
        absent = {m for m in declared if not m.startswith("__") and not hasattr(cls, m)}
        assert not absent, f"the stub declares _core.{name}.{sorted(absent)}, which is not there"


# ---------------------------------------------------------------------- errors --------------


def test_every_error_einheit_form_raises_is_an_einheit_form_error() -> None:
    from einheit.form.cbor import CborError
    from einheit.form.codec import ArtifactError

    classes = [
        value
        for value in vars(errors).values()
        if inspect.isclass(value) and issubclass(value, Exception)
    ]
    assert len(classes) >= 10
    for cls in [*classes, ArtifactError, CborError]:
        assert issubclass(cls, errors.EinheitFormError), cls
        assert getattr(einheit.form, cls.__name__, cls) is cls


@pytest.mark.parametrize(
    ("trigger", "expected", "message"),
    [
        (lambda: Model.from_bytes(b"not a model"), errors.SchemaError, None),
        (
            lambda: check_requirement("about 1"),
            errors.SchemaError,
            "version",
        ),
        (
            lambda: load("/no/such/library.so"),
            errors.PluginError,
            "library.so",
        ),
        (
            lambda: Knapsack.sample(__import__("random").Random(1), wide=True),
            errors.SchemaError,
            "takes no option",
        ),
    ],
)
def test_an_error_a_user_triggers_is_typed_and_carries_the_cores_message(
    trigger: object, expected: type[Exception], message: str | None
) -> None:
    assert callable(trigger)
    with pytest.raises(expected, match=message) as raised:
        trigger()
    assert str(raised.value)
