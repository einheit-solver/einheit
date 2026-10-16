"""Vector cost ports: ``Port.cost(sense, index=…)`` — one epigraph per element.

A time-expanded structure charges a cost per period, and the parent weighs the periods apart.
The sign check that keeps an epigraph tight applies per element: on the DAG for a constant
weight, at bind for a data-dependent one.
"""

from __future__ import annotations

import itertools

import pytest

from einheit import solve
from einheit.form import ElementExpr, Model, RelExpr, TypeMismatchError
from einheit.form.errors import CostPortSignError
from einheit.form.structure import Formulation, Input, Port, Structure, formulation


class Stock(Structure):
    """Make to meet demand, carry what is left; each period pays a setup and holding."""

    periods = Input.set()
    follows = Input.subset(before="periods", after="periods")
    demand = Input.param("periods")
    setup = Input.param("periods")
    hold = Input.param("periods")
    make = Port.var("periods", ub=100.0)
    cost = Port.cost("min", index="periods")

    @formulation(default=True)
    def standard(self, f: Formulation) -> None:
        stock = f.var("stock", index=self.periods)
        on = f.var("on", index=self.periods, ub=1.0, vtype="bin")

        @f.forall(self.periods, name="balance")
        def _(t: ElementExpr) -> RelExpr:  # pyright: ignore[reportUnusedFunction]
            follows = self.follows.where(lambda q: q.proj("after") == t)
            carried = f.sum(follows, lambda q: stock[q.proj("before")])
            return carried + self.make[t] - self.demand[t] == stock[t]

        f.add(f.forall(self.periods, lambda t: self.make[t] <= 100 * on[t], name="setup"))
        f.charge(self.cost, lambda t: self.setup[t] * on[t] + self.hold[t] * stock[t])


def _plan() -> tuple[Model, dict[str, object]]:
    m = Model("plan")
    lots = m.add(Stock(), name="lots")
    periods = m.set("lots.periods")
    discount = m.param("discount", index=periods)
    m.minimize(m.sum(periods, lambda t: discount[t] * lots.cost[t]))
    ps = ["p1", "p2", "p3", "p4"]
    data: dict[str, object] = {
        "lots.periods": ps,
        "lots.follows": list(itertools.pairwise(ps)),
        "lots.demand": {"p1": 20, "p2": 50, "p3": 10, "p4": 40},
        "lots.setup": dict.fromkeys(ps, 90),
        "lots.hold": dict.fromkeys(ps, 1.5),
        "discount": {"p1": 1.0, "p2": 0.95, "p3": 0.9, "p4": 0.86},
    }
    return m, data


def test_an_indexed_cost_port_charges_each_element() -> None:
    m, data = _plan()
    flat = m.bind(data).flat
    assert [c.name for c in flat.columns if c.var == "lots.cost"] == [
        "lots.cost[p1]",
        "lots.cost[p2]",
        "lots.cost[p3]",
        "lots.cost[p4]",
    ]
    assert sum(r.name.startswith("lots.standard.charge[") for r in flat.rows) == 4
    result = solve(m.problem(data))
    assert result.status == "optimal"
    assert result.objective == pytest.approx(267.15)


def test_the_sign_check_names_the_element_the_data_pushes_the_wrong_way() -> None:
    m, data = _plan()
    with pytest.raises(CostPortSignError, match=r"lots\.cost\[p3\]"):
        m.bind({**data, "discount": {"p1": 1.0, "p2": 0.95, "p3": -0.5, "p4": 0.86}})


def test_a_constant_wrong_sign_is_refused_on_the_dag() -> None:
    m = Model()
    lots = m.add(Stock(), name="lots")
    periods = m.set("lots.periods")
    with pytest.raises(CostPortSignError):
        m.minimize(m.sum(periods, lambda t: -1 * lots.cost[t]))


def test_an_indexed_cost_port_is_charged_per_element() -> None:
    with pytest.raises(TypeMismatchError, match="per element"):

        class Wrong(Structure):  # pyright: ignore[reportUnusedClass]
            items = Input.set()
            cost = Port.cost("min", index="items")

            @formulation(default=True)
            def only(self, f: Formulation) -> None:
                f.charge(self.cost, f.const(1.0))


def test_a_scalar_cost_port_is_charged_one_expression() -> None:
    with pytest.raises(TypeMismatchError, match="scalar cost port"):

        class Wrong(Structure):  # pyright: ignore[reportUnusedClass]
            items = Input.set()
            cost = Port.cost("min")

            @formulation(default=True)
            def only(self, f: Formulation) -> None:
                f.charge(self.cost, lambda t: f.const(1.0))
