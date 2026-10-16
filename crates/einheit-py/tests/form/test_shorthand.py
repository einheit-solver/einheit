"""Construction shorthand: ``@m.forall``, ``m.sum(set, fn)`` and ``A.where(fn)``.

The explicit-binder form is canonical — it is what the serializer sees — and the shorthand only
shortens writing it: a model written either way interns to the same DAG, so it has the same
fingerprint and the same bytes. A function body gets symbols, so it cannot branch on data.
"""

from __future__ import annotations

from typing import Any

import pytest

from einheit.form import ElementExpr, Model, RelExpr, SymbolicValueError, TypeMismatchError
from einheit.form.structure import Formulation, Input, Port, Structure, formulation


def _transport_explicit() -> Model:
    m = Model("transport")
    plants, markets = m.set("Plants"), m.set("Markets")
    routes = m.subset(m.productset(plant=plants, market=markets), "Routes")
    supply, demand = m.param("supply", index=plants), m.param("demand", index=markets)
    cost, ship = m.param("cost", index=routes), m.var("ship", index=routes)
    p, k = plants.element(), markets.element()
    r, s, t = routes.element(), routes.element(), routes.element()
    m.add(
        m.forall(
            p, m.sum(r, ship[r], over=routes.where(r, r.plant == p)) <= supply[p], name="supply"
        )
    )
    m.add(
        m.forall(
            k, m.sum(s, ship[s], over=routes.where(s, s.market == k)) >= demand[k], name="demand"
        )
    )
    m.minimize(m.sum(t, cost[t] * ship[t]))
    return m


def _transport_shorthand() -> Model:
    m = Model("transport")
    plants, markets = m.set("Plants"), m.set("Markets")
    routes = m.subset(m.productset(plant=plants, market=markets), "Routes")
    supply, demand = m.param("supply", index=plants), m.param("demand", index=markets)
    cost, ship = m.param("cost", index=routes), m.var("ship", index=routes)

    @m.forall(plants, name="supply")
    def _(p: ElementExpr) -> RelExpr:  # pyright: ignore[reportUnusedFunction]
        return m.sum(routes.where(lambda r: r.plant == p), lambda r: ship[r]) <= supply[p]

    m.add(
        m.forall(
            markets,
            lambda k: m.sum(routes.where(lambda s: s.market == k), lambda s: ship[s]) >= demand[k],
            name="demand",
        )
    )
    m.minimize(m.sum(routes, lambda t: cost[t] * ship[t]))
    return m


def test_shorthand_builds_the_same_model() -> None:
    explicit, shorthand = _transport_explicit(), _transport_shorthand()
    assert shorthand.fingerprint() == explicit.fingerprint()
    assert shorthand.to_bytes() == explicit.to_bytes()


def test_the_decorator_adds_the_family_and_returns_it() -> None:
    m = Model()
    items = m.set("Items")
    x = m.var("x", index=items, ub=1.0)

    @m.forall(items, name="cap")
    def cap(i: ElementExpr) -> RelExpr:  # pyright: ignore[reportUnusedFunction]
        return x[i] <= 1

    assert cap.node_id in m.roots
    assert [r.name for r in m.bind({"Items": ["a", "b"]}).flat.rows] == ["cap[a]", "cap[b]"]


def _weights(shorthand: bool) -> type[Structure]:
    """The same structure — same name, same meaning — written either way."""
    if not shorthand:

        class Weights(Structure):  # pyright: ignore[reportRedeclaration]
            items = Input.set()
            weight = Input.param("items")
            pick = Port.var("items", ub=1.0)
            total = Port.cost("max")

            @formulation(default=True)
            def only(self, f: Formulation) -> None:
                i, j = self.items.element(), self.items.element()
                f.add(f.forall(i, self.pick[i] <= 1, name="cap"))
                f.charge(self.total, f.sum(j, self.weight[j] * self.pick[j]))

        return Weights

    class Weights(Structure):
        items = Input.set()
        weight = Input.param("items")
        pick = Port.var("items", ub=1.0)
        total = Port.cost("max")

        @formulation(default=True)
        def only(self, f: Formulation) -> None:
            @f.forall(self.items, name="cap")
            def _(i: ElementExpr) -> RelExpr:  # pyright: ignore[reportUnusedFunction]
                return self.pick[i] <= 1

            f.charge(self.total, f.sum(self.items, lambda j: self.weight[j] * self.pick[j]))

    return Weights


def test_a_structure_written_in_shorthand_is_the_same_structure() -> None:
    explicit, shorthand = _weights(False), _weights(True)
    assert shorthand.to_bytes() == explicit.to_bytes()
    models: list[Model] = []
    for structure in (explicit, shorthand):
        m = Model()
        handle: Any = m.add(structure(), name="s")
        m.maximize(handle.total)
        models.append(m)
    assert models[0].fingerprint() == models[1].fingerprint()


def test_a_function_body_cannot_branch_on_data() -> None:
    m = Model()
    items = m.set("Items")
    size = m.param("size", index=items)
    x = m.var("x", index=items)
    with pytest.raises(SymbolicValueError):

        @m.forall(items, name="clever")
        def _(i: ElementExpr) -> RelExpr:  # pyright: ignore[reportUnusedFunction]
            return x[i] <= (10 if size[i] > 20 else 5)


def test_the_shorthand_refuses_what_it_cannot_mean() -> None:
    m = Model()
    items = m.set("Items")
    x = m.var("x", index=items)
    i = items.element()
    with pytest.raises(TypeMismatchError, match="function of the set's element"):
        m.sum(items, x[i])  # pyright: ignore[reportCallIssue, reportArgumentType]
    with pytest.raises(TypeMismatchError, match="takes no over="):
        m.forall(items, lambda e: x[e] <= 1, over=items)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownLambdaType]
    with pytest.raises(TypeMismatchError, match="one function"):
        items.where(i)  # pyright: ignore[reportCallIssue, reportArgumentType]
