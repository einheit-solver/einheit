"""Native indicators: ``z = 1 ⇒ relation``, enforced by the solver, not written as rows.

An indicator is a formulation's statement. A formulation stating one is picked only for a solver
that enforces indicators, so ``Implication`` and ``Cardinality`` realize without a bound where the
solver can, and stay unrealizable where it cannot. einheit-mip enforces them; each mechanism is
pinned beside the case that breaks it.
"""

from __future__ import annotations

import math
import random

import pytest

from cross_language import FIXTURES
from einheit import solve
from einheit.form import DataGapError, Model, TypeMismatchError
from einheit.form.errors import EinheitFormError
from einheit.form.library import Cardinality, Implication
from einheit.form.structure import Formulation, Input, Port, Structure, formulation
from einheit.form.verify import verify_realizations

INF = math.inf
#: What einheit enforces natively.
NATIVE = ("indicator",)


def _unbounded_row() -> Model:
    """``b = 1 ⇒ x - y ≥ 4`` over unbounded ``x, y ≥ 0``: the row ``4 - x + y`` has no upper
    bound, so no big-M exists. ``max 10·b - x - y`` is 6, at ``b = 1, x = 4``."""
    m = Model()
    b = m.var("b", ub=1.0, vtype="bin")
    x, y = m.var("x"), m.var("y")
    m.add(Implication(lhs=b, rhs=x - y >= 4), name="imp")
    m.maximize(10 * b - x - y)
    return m


def test_an_implication_with_an_unbounded_row_solves_natively() -> None:
    solution = solve(_unbounded_row().problem({}))
    assert solution.status == "optimal"
    assert solution.objective == pytest.approx(6.0)
    assert solution.realization == {"imp": "native"}
    assert (solution.values["b"], solution.values["x"]) == (1.0, 4.0)


def test_a_consumer_that_enforces_no_indicator_finds_it_unrealizable() -> None:
    m = _unbounded_row()
    report = m.check_data({})
    assert report.unrealizable == (
        ("imp", (("big_m", ("imp.bound",)), ("native", ("indicator constraints",)))),
    )
    with pytest.raises(DataGapError, match="no formulation of imp is eligible"):
        m.bind({})
    with pytest.raises(TypeMismatchError, match="cannot enforce"):
        m.bind({}, select={"imp": "native"})
    # Told the solver enforces indicators, bind picks the native formulation.
    [pick] = m.bind({}, enforces=NATIVE).picks
    assert (pick.formulation, pick.reason) == ("native", "available")


def test_a_bound_keeps_the_big_m_default() -> None:
    m = Model()
    b = m.var("b", ub=1.0, vtype="bin")
    z = m.var("z")
    m.add(Implication(lhs=b, rhs=z <= 5, bound=20), name="imp")
    m.maximize(z + 3 * b)
    solution = solve(m.problem({}))
    assert solution.realization == {"imp": "big_m"}
    assert solution.objective == pytest.approx(25.0)


def test_the_flat_model_carries_the_indicator_not_a_row() -> None:
    flat = _unbounded_row().bind({}, enforces=NATIVE).flat
    assert flat.rows == ()
    [indicator] = flat.indicators
    assert flat.columns[indicator.column].name == "b"
    assert indicator.active is True
    assert indicator.row.name == "imp.native.implication"
    # row = 4 - x + y ≤ 0, i.e. -x + y ≤ -4.
    x, y = flat.column("x"), flat.column("y")
    assert indicator.row.coeffs == ((x, -1.0), (y, 1.0))
    assert (indicator.row.lo, indicator.row.hi) == (-INF, -4.0)
    # A point switching it on must satisfy it; one switching it off need not.
    on, off = [0.0] * flat.num_cols, [0.0] * flat.num_cols
    on[indicator.column] = 1.0
    assert flat.max_violation(on) == 4.0
    assert flat.max_violation(off) == 0.0


def test_a_condition_of_one_minus_z_is_active_at_zero() -> None:
    m = Model()
    items = m.set("I")
    v = m.var("v", index=items, lb=-10.0)
    m.add(Cardinality(items=items, k=1, x=v), name="card")
    w = m.param("w", index=items)
    m.add(m.forall(items, lambda i: v[i] <= w[i]), name="cap")
    m.maximize(m.sum(items, lambda i: v[i]))
    data = {"I": ["a", "b", "c"], "w": {"a": 3, "b": 5, "c": 4}}
    flat = m.bind(data, enforces=NATIVE).flat
    assert [i.active for i in flat.indicators] == [False, False, False]
    assert [flat.columns[i.column].name for i in flat.indicators] == [
        "card.chosen[a]",
        "card.chosen[b]",
        "card.chosen[c]",
    ]
    solution = solve(m.problem(data))
    assert solution.realization == {"card": "native"}
    assert solution.objective == pytest.approx(5.0)


def test_an_undecided_indicator_can_make_the_relaxation_unbounded_but_not_the_model() -> None:
    # z = 1 ⇒ y ≤ 5 and w = 1 - z ⇒ y ≤ 3: the relaxation without either row is unbounded, every
    # way of deciding them is bounded, and the optimum is 5.
    m = Model()
    z, w = m.var("z", ub=1.0, vtype="bin"), m.var("w", ub=1.0, vtype="bin")
    y = m.var("y")
    m.add(z + w == 1, name="either")
    m.add(Implication(lhs=z, rhs=y <= 5), name="on")
    m.add(Implication(lhs=w, rhs=y <= 3), name="off")
    m.maximize(y)
    solution = solve(m.problem({}))
    assert solution.status == "optimal"
    assert solution.objective == pytest.approx(5.0)


def test_an_unbounded_model_through_an_indicator_is_unbounded() -> None:
    # z = 1 ⇒ y ≤ 5 alone: z = 0 leaves y free.
    m = Model()
    z = m.var("z", ub=1.0, vtype="bin")
    y = m.var("y")
    m.add(Implication(lhs=z, rhs=y <= 5), name="on")
    m.maximize(y)
    assert solve(m.problem({})).status == "unbounded"


def test_an_integral_point_that_breaks_a_switched_on_row_is_branched_on() -> None:
    # The relaxation's optimum puts z = 1 and y = 9 (the row y ≤ 2 is not in it until z is
    # decided); the true optimum decides z = 0, y = 4.
    m = Model()
    z = m.var("z", ub=1.0, vtype="bin")
    y = m.var("y", ub=9.0)
    m.add(Implication(lhs=z, rhs=y <= 2), name="imp")
    m.add(y <= 4 + 5 * z)
    m.maximize(y + z)
    solution = solve(m.problem({}))
    assert (solution.objective, solution.values["z"], solution.values["y"]) == pytest.approx(
        (4.0, 0.0, 4.0), abs=1e-9
    )


class Switched(Structure):
    """``switch = 1 ⇒ x ≤ 2``, with the switch read from data: a constant condition."""

    switch = Input.scalar()
    x = Port.scalar(ub=10.0)

    @formulation(default=True)
    def native(self, f: Formulation) -> None:
        f.add(self.switch.implies(self.x <= 2), name="cap")


def test_a_constant_condition_is_a_row_or_nothing() -> None:
    m = Model()
    m.add(Switched(), name="s")

    def flat_for(switch: float) -> tuple[int, int]:
        flat = m.bind({"s.switch": switch}, enforces=NATIVE).flat
        return len([r for r in flat.rows if r.family == "s.native.cap"]), len(flat.indicators)

    assert flat_for(1) == (1, 0)
    assert flat_for(0) == (0, 0)
    with pytest.raises(EinheitFormError, match="not binary"):
        flat_for(0.5)


class Loose(Structure):
    """An indicator whose condition is a continuous variable — not a binary condition."""

    on = Port.scalar(ub=1.0)
    x = Port.scalar(ub=10.0)

    @formulation(default=True)
    def native(self, f: Formulation) -> None:
        f.add(self.on.implies(self.x <= 1), name="imp")


def test_a_condition_that_is_not_binary_is_refused() -> None:
    m = Model()
    m.add(Loose(), name="loose")
    with pytest.raises(EinheitFormError, match="not binary"):
        m.bind({}, enforces=NATIVE)


def test_a_model_states_an_implication_as_the_structure_not_a_bare_indicator() -> None:
    m = Model()
    b = m.var("b", ub=1.0, vtype="bin")
    x = m.var("x")
    items = m.set("I")
    v = m.var("v", index=items)
    with pytest.raises(TypeMismatchError, match="Implication"):
        m.add(b.implies(x <= 1))
    with pytest.raises(TypeMismatchError, match="Implication"):
        m.add(m.forall(items, lambda i: b.implies(v[i] <= 1)))
    with pytest.raises(TypeMismatchError, match="takes a relation"):
        b.implies(x + 1)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "structure", [Implication, Cardinality], ids=["Implication", "Cardinality"]
)
def test_the_native_realization_keeps_the_projection_contract(structure: type[Structure]) -> None:
    sample = getattr(structure, "sample")  # noqa: B009 — both offer one
    report = verify_realizations(structure, sample, samples=8, directions=6, seed=11)
    assert report.ok, report.summary()
    assert "native" in report.formulations and report.reaches > 0


class Inverted(Implication):
    """The native realization with its condition flipped: the row holds where ``on`` is 0."""

    @formulation
    def native(self, f: Formulation) -> None:
        f.add((1 - self.on).implies(self.row <= 0), name="implication")


def test_a_wrong_native_realization_is_caught() -> None:
    report = verify_realizations(Inverted, Implication.sample, samples=4, directions=6, seed=2)
    assert not report.ok


def test_the_promise_is_what_makes_big_m_and_native_agree() -> None:
    class Unpromised(Implication):
        def promise(self, m: Model) -> None:
            del m

    report = verify_realizations(Unpromised, Implication.sample, samples=4, directions=8, seed=5)
    assert not report.ok


def test_a_sampled_cardinality_with_no_bound_solves() -> None:
    drawn = Cardinality.sample(random.Random(4))
    del drawn["bound"]
    m = Model()
    m.add(Cardinality(), name="s")
    solution = solve(m.problem({f"s.{k}": v for k, v in drawn.items()}))
    assert solution.realization == {"s": "native"}


@pytest.mark.parametrize(
    "fixture", [f for f in FIXTURES if f.enforces], ids=[f.name for f in FIXTURES if f.enforces]
)
def test_the_indicator_fixtures_solve_to_their_hand_optima(fixture: object) -> None:
    from cross_language import Fixture

    assert isinstance(fixture, Fixture)
    flat = fixture.build().bind(fixture.data, enforces=fixture.enforces).flat
    assert flat.indicators
    result = flat.solve()
    assert result.status == "optimal"
    assert result.objective == pytest.approx(fixture.optimum)
