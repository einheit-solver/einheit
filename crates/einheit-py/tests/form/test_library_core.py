"""The structure library lives in the core: each class is a view of the core's template, with
typed handles, the core's sampler, and the subclassing a Python structure has.

The templates themselves are pinned in the core (``crates/einheit-form/tests/library.rs``,
against the files the Python library traced before it moved).
"""

from __future__ import annotations

import random
from typing import cast

import pytest

from einheit.form import Model, SchemaError
from einheit.form.library import FacilityLocation, Knapsack, LotSizing
from einheit.form.structure import Formulation, Structure, formulation
from einheit.form.symbolic import ElementExpr, Expr, ParamRef, RelExpr, SetExpr, VarRef


def test_a_library_class_is_the_cores_template() -> None:
    from einheit.form import _core
    from einheit.form.codec import _producer  # pyright: ignore[reportPrivateUsage]

    assert Knapsack.to_bytes() == _core.library_template("Knapsack", _producer())
    assert Knapsack.formulations() == ("mip",)


def test_its_handles_are_the_annotated_ones() -> None:
    m = Model()
    k = m.add(Knapsack(), name="k")
    assert isinstance(k.items, SetExpr)
    assert isinstance(k.value, ParamRef)
    assert isinstance(k.capacity, Expr)
    assert isinstance(k.pick, VarRef)
    assert isinstance(k.total, Expr)


def test_annotations_that_are_not_the_cores_are_refused() -> None:
    with pytest.raises(SchemaError, match="annotates its handles"):

        class Partial(Structure, core="Knapsack"):  # pyright: ignore[reportUnusedClass]
            items: SetExpr

    with pytest.raises(SchemaError, match="annotates its handles"):

        class WrongKind(Structure, core="Knapsack"):  # pyright: ignore[reportUnusedClass]
            items: SetExpr
            value: ParamRef
            weight: ParamRef
            capacity: Expr
            pick: Expr
            total: Expr


def test_a_name_the_core_library_lacks_is_refused() -> None:
    with pytest.raises(SchemaError, match="no structure"):

        class Missing(Structure, core="Teleport"):  # pyright: ignore[reportUnusedClass]
            pass


def test_the_sampler_is_the_cores_and_takes_its_options() -> None:
    a = FacilityLocation.sample(random.Random(3), facilities=3, customers=4)
    b = FacilityLocation.sample(random.Random(3), facilities=3, customers=4)
    assert a == b
    assert len(cast("list[str]", a["facilities"])) == 3
    assert len(cast("list[str]", a["customers"])) == 4
    assert "capacity" in LotSizing.sample(random.Random(1), capacitated=True)
    assert "capacity" not in LotSizing.sample(random.Random(1))
    with pytest.raises(SchemaError, match="takes no option"):
        _ = Knapsack.sample(random.Random(1), capacitated=True)


class Bounded(Knapsack):
    """The knapsack's MIP replaced by one with an extra row: an override keeps its place."""

    @formulation(default=True)
    def mip(self, f: Formulation) -> None:
        i, j = self.items.element(), self.items.element()
        f.add(f.sum(i, self.weight[i] * self.pick[i]) <= self.capacity, name="capacity")
        f.add(f.forall(self.items, lambda k: self.pick[k] <= 1, name="at_most_one"))
        f.charge(self.total, f.sum(j, self.value[j] * self.pick[j]))

    @formulation
    def greedy_free(self, f: Formulation) -> None:
        def worth(i: ElementExpr) -> Expr:
            return self.value[i] * self.pick[i]

        def fits(i: ElementExpr) -> RelExpr:
            return self.weight[i] * self.pick[i] <= self.capacity

        f.add(f.forall(self.items, fits, name="each"))
        f.add(f.sum(self.items, lambda i: self.weight[i] * self.pick[i]) <= self.capacity)
        f.charge(self.total, f.sum(self.items, worth))


def test_a_subclass_overrides_a_formulation_in_place_and_adds_one() -> None:
    assert Bounded.formulations() == ("mip", "greedy_free")
    graph, decl = Bounded.declaration()
    names = [graph.node(c).get("name") for c in graph.node(decl).children]
    assert names.index("mip") < names.index("greedy_free")
    # The algorithms the core's Knapsack names stay, after the formulations.
    assert Bounded.__template__.named_references.keys() == {"dp", "cover"}
