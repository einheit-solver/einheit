"""Static selection: ``when=`` preferences, lazy capability, and the artifact.

The acceptance bar: static selection picks a valid realization per structure — the same one for
the same data in every consumer — and says which and why.
"""

from __future__ import annotations

import pytest

from einheit.form import Model, SchemaError, TypeMismatchError
from einheit.form.library import Circuit
from einheit.form.structure import Formulation, Input, Port, Structure, card, formulation


class Choice(Structure):
    """Two equivalent encodings of ``total ≥ Σ x``; the second preferred from three items on."""

    items = Input.set()
    x = Port.var("items", ub=1.0)
    total = Port.cost()

    @formulation(default=True)
    def summed(self, f: Formulation) -> None:
        i = self.items.element()
        f.charge(self.total, f.sum(i, self.x[i]))

    @formulation(when=lambda s: card(s.items) >= 3)
    def mirrored(self, f: Formulation) -> None:
        i = self.items.element()
        copy = f.var("copy", index=self.items)
        j = self.items.element()
        f.add(f.forall(j, copy[j] == self.x[j], name="copy"))
        f.charge(self.total, f.sum(i, copy[i]))


def _choice() -> Model:
    m = Model()
    c = m.add(Choice(), name="c")
    m.minimize(c.total)
    return m


def test_a_preferred_formulation_is_picked_when_its_predicates_hold() -> None:
    small = _choice().bind({"c.items": ["a", "b"]})
    large = _choice().bind({"c.items": ["a", "b", "d"]})
    assert [(p.formulation, p.reason) for p in small.picks] == [("summed", "default")]
    assert [(p.formulation, p.reason) for p in large.picks] == [("mirrored", "when")]


def test_an_explicit_pick_overrides_a_preference() -> None:
    # when= is a preference; every formulation is valid on every instance.
    inst = _choice().bind({"c.items": ["a"]}, select={"c": "mirrored"})
    assert [(p.formulation, p.reason) for p in inst.picks] == [("mirrored", "selected")]


class Unstated(Structure):
    """A default and an alternative that states no preference."""

    x = Port.scalar(ub=1.0)

    @formulation(default=True)
    def plain(self, f: Formulation) -> None:
        f.add(self.x <= 1)

    @formulation
    def other(self, f: Formulation) -> None:
        f.add(self.x <= 1, name="same")


def test_a_formulation_without_when_is_only_picked_by_name() -> None:
    # No when= is no preference, not a predicate that holds vacuously.
    m = Model()
    m.add(Unstated(), name="u")
    assert [(p.formulation, p.reason) for p in m.bind({}).picks] == [("plain", "default")]
    picked = m.bind({}, select={"u": "other"}).picks
    assert [(p.formulation, p.reason) for p in picked] == [("other", "selected")]


def test_what_a_predicate_reads_is_always_demanded() -> None:
    m = _choice()
    [items] = m.demand().sets
    assert (items.name, items.realizations) == ("c.items", ())


def test_the_default_states_no_when_and_needs_no_lazy_cuts() -> None:
    with pytest.raises(SchemaError, match="states no when="):

        class Conditional(Structure):  # pyright: ignore[reportUnusedClass]
            items = Input.set()
            x = Port.scalar()

            @formulation(default=True, when=lambda s: card(s.items) >= 1)
            def only(self, f: Formulation) -> None:
                f.add(self.x <= 1)

    with pytest.raises(SchemaError, match="states no when="):

        class Lazy(Structure):  # pyright: ignore[reportUnusedClass]
            x = Port.scalar()

            @formulation(default=True)
            def only(self, f: Formulation) -> None:
                f.add(self.x <= 1)
                f.lazy("einheit.subtour_elimination")


def test_a_predicate_cannot_read_a_decision_variable() -> None:
    with pytest.raises(TypeMismatchError, match="decided by data"):

        class Peek(Structure):  # pyright: ignore[reportUnusedClass]
            x = Port.scalar()

            @formulation(default=True)
            def base(self, f: Formulation) -> None:
                f.add(self.x <= 1)

            @formulation(when=lambda s: s.x >= 1)
            def other(self, f: Formulation) -> None:
                f.add(self.x <= 1)


def _tour(size: int) -> tuple[Model, dict[str, object]]:
    nodes = [f"n{k}" for k in range(size)]
    arcs = [(u, v) for u in nodes for v in nodes if u != v]
    m = Model()
    c = m.add(Circuit(), name="tour")
    m.minimize(c.total)
    data: dict[str, object] = {
        "tour.nodes": nodes,
        "tour.arcs": arcs,
        "tour.length": {a: 1 + (hash(a) % 5) for a in arcs},
        "tour.start": [nodes[0]],
    }
    return m, data


def test_a_formulation_needing_lazy_cuts_is_never_picked_for_a_flat_model() -> None:
    # Eight nodes satisfy DFJ's when=, but a flat model handed to a solver has no cut loop, so
    # its rows alone would be a relaxation: bind keeps the default.
    m, data = _tour(8)
    assert [(p.formulation, p.reason) for p in m.bind(data).picks] == [("mtz", "default")]
    with pytest.raises(TypeMismatchError, match="cannot run"):
        m.bind(data, select={"tour": "dfj"})


def test_a_consumer_that_runs_the_cut_loop_takes_the_preferred_lazy_formulation() -> None:
    from einheit.form.bind import bind
    from einheit.form.registry import algorithms

    separators = {a.id for a in algorithms() if a.kind == "separator"}
    m, data = _tour(8)
    inst = bind(m.graph, m.roots, data, mode="demand", runs=lambda i: i in separators)
    assert [(p.formulation, p.reason) for p in inst.picks] == [("dfj", "when")]
    assert inst.lazies == (("tour", "einheit.subtour_elimination"),)


def test_an_attachment_names_its_inputs_and_round_trips() -> None:
    m, data = _tour(3)
    [attach] = [r for r in m.roots if m.graph.node(r).kind.name == "STRUCT_ATTACH"]
    node = m.graph.node(attach)
    assert node.attr("inputs") == ("nodes", "arcs", "length", "start")
    again = Model.from_bytes(m.to_bytes())
    assert again.to_bytes() == m.to_bytes()
    assert again.bind(data).flat == m.bind(data).flat


class Bounded(Structure):
    """on = 1 ⇒ x ≤ 0 for x in [0, 10], three ways; ``bound`` (big-M) is optional."""

    x = Port.scalar(ub=10.0)
    on = Port.scalar(ub=1.0, vtype="bin")
    bound = Input.scalar(optional=True)
    items = Input.set()

    @formulation(default=True)
    def big_m(self, f: Formulation) -> None:
        f.add(self.x <= self.bound * (1 - self.on), name="implication")

    @formulation(when=lambda s: card(s.items) >= 2)
    def tight(self, f: Formulation) -> None:
        f.add(self.x <= self.bound * (1 - self.on), name="implication")
        f.add(self.x <= 10, name="box")

    @formulation
    def boxed(self, f: Formulation) -> None:
        f.add(self.x <= 10 * (1 - self.on), name="implication")


def _bounded(**args: object) -> Model:
    m = Model()
    b = m.add(Bounded(**args), name="b")
    m.maximize(b.x - 3 * b.on)
    return m


def test_an_absent_optional_input_makes_its_readers_ineligible() -> None:
    m = _bounded()
    few, many = {"b.items": ["i"]}, {"b.items": ["i", "j"]}
    # Present: the default, or the when= preference that holds.
    assert [(p.formulation, p.reason) for p in m.bind({**few, "b.bound": 10}).picks] == [
        ("big_m", "default")
    ]
    assert [(p.formulation, p.reason) for p in m.bind({**many, "b.bound": 10}).picks] == [
        ("tight", "when")
    ]
    # Absent: the preference is passed over, the default is not eligible, the first eligible one is.
    assert [(p.formulation, p.reason) for p in m.bind(many).picks] == [("boxed", "available")]


def test_an_explicit_pick_makes_its_optional_inputs_required() -> None:
    report = _bounded().check_data({"b.items": ["i"]}, select={"b": "big_m"})
    assert report.missing("b.bound") == ((),)


def test_an_optional_input_given_by_the_call_is_present() -> None:
    inst = _bounded(bound=10).bind({"b.items": ["i"]})
    assert [(p.formulation, p.reason) for p in inst.picks] == [("big_m", "default")]


def test_an_optional_parameter_has_no_default() -> None:
    with pytest.raises(TypeMismatchError, match="optional or has a default"):
        Model().param("p", default=1.0, optional=True)
