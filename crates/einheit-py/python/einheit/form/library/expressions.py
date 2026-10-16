"""Expression-level structures (§11.1, Tier A) — small components with interchangeable encodings.

Each is written the way the spec's library is meant to be read: the inputs and ports are the
whole interface, every formulation is a complete MIP encoding of the same meaning, and each class
offers a ``sample`` instance generator, so :func:`~einheit.form.verify.verify_realizations` can
check its projection contract on demand.

* :class:`Abs` — ``c ≥ |x|`` as an epigraph cost port: the smallest projection contract there is.
* :class:`PiecewiseLinear` — ``y = f(x)`` for a piecewise-linear ``f``: the textbook case of one
  meaning with several formulations of different size and strength.
* :class:`Implication` — ``lhs = 1 ⇒ rhs`` over expressions, written as a call:
  ``m.add(Implication(lhs=b, rhs=x + 2 * y <= 5, bound=M))``; the big-M ``bound`` is optional,
  and without it the instance is unrealizable until a formulation that needs none exists.
* :class:`IndexedImplication` — ``on = 1 ⇒ Σ coef·v ≤ rhs`` over a data-indexed row with every
  ``v`` in a box: big-M against the per-variable convex hull. The big-M ``bound`` is optional, so
  its presence decides the formulation: given, big-M is the default; absent, the hull.
* :class:`Cardinality` — at most ``k`` members of an indexed family are nonzero. Its big-M
  ``bound`` is optional, as for :class:`Implication`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

from einheit.form.errors import TypeMismatchError
from einheit.form.structure import Structure
from einheit.form.symbolic import Expr, ParamRef, RelExpr, SetExpr, VarRef

if TYPE_CHECKING:
    from einheit.form.model import Model
    from einheit.form.structure import StructureCall

__all__ = [
    "Abs",
    "Cardinality",
    "Distance",
    "Implication",
    "IndexedImplication",
    "PiecewiseLinear",
]


class Abs(Structure, core="Abs"):
    """``value ≥ |x|`` — the absolute value of a port, as an epigraph cost port (§7.5).

    Minimizing ``value`` makes it ``|x|`` exactly; that is the only sense in which an absolute
    value is linear-representable without binaries, and it is what both formulations encode.
    """

    x: Expr
    value: Expr


class Distance(Structure, core="Distance"):
    """``value >= |a - b|`` — built by attaching :class:`Abs` inside its formulation.

    The smallest nested structure: the inner instance's port reads as ``a - b``, and its
    cost port is charged to this one's. Selecting the inner realization is done by its path,
    ``<instance>.via_abs.abs``.
    """

    a: Expr
    b: Expr
    value: Expr


class PiecewiseLinear(Structure, core="PiecewiseLinear"):
    """``y = f(x)`` for the piecewise-linear ``f`` through breakpoints ``(at[p], height[p])``.

    ``segments`` lists the consecutive breakpoint pairs ``(lo, hi)`` with ``at[lo] < at[hi]``;
    ``x`` ranges over ``[at[first], at[last]]``. Both formulations are exact, so they project to
    the same graph of ``f`` — they differ in size and in their LP relaxations.
    """

    points: SetExpr
    segments: SetExpr
    at: ParamRef
    height: ParamRef
    x: Expr
    y: Expr


class Implication(Structure, core="Implication"):
    """``lhs = 1 ⇒ rhs``, for a binary variable ``lhs`` and a linear relation ``rhs``.

    Written as a call: ``m.add(Implication(lhs=b, rhs=x + 2 * y <= 5, bound=M))``. The relation
    becomes one row, ``row ≤ 0`` (``row = a - b`` for ``a <= b``, ``b - a`` for ``a >= b``); ``lhs``
    and ``row`` are ports given the model's own variable and expression, so nothing is duplicated.
    Each argument is mapped or, omitted, exposed on its own.

    ``bound`` is optional: an upper bound on the row wherever ``lhs = 0``, the big-M — a promise
    the caller's model keeps. With it, ``big_m`` (the default) states ``row ≤ bound·(1 - lhs)``.
    ``native`` states the implication as an indicator, which the solver enforces: it needs no
    bound, and is picked where the bound is absent and the solver enforces indicators. With
    neither, the instance is reported unrealizable.
    """

    on: Expr
    row: Expr
    bound: Expr

    def __new__(
        cls,
        lhs: Expr | None = None,
        rhs: RelExpr | None = None,
        *,
        bound: float | Expr | None = None,
    ) -> StructureCall[Self]:
        args: dict[str, object] = {}
        if lhs is not None:
            args["on"] = lhs
        if rhs is not None:
            graph = rhs.graph
            rel = graph.node(rhs.node_id)
            op = rel.get("op")
            if op not in ("le", "ge"):
                raise TypeMismatchError(
                    "Implication takes rhs of the form a <= b or a >= b; for a = b add two "
                    "implications"
                )
            a, b = (Expr(graph, child) for child in rel.children)
            args["row"] = a - b if op == "le" else b - a
        if bound is not None:
            args["bound"] = bound
        return super().__new__(cls, **args)

    def promise(self, m: Model) -> None:
        # Where the implication is on the row is at most 0, below any bound the sampler draws.
        m.add(self.row <= self.bound)


class IndexedImplication(Structure, core="IndexedImplication"):
    """``on = 1 ⇒ Σ coef·v ≤ rhs``, with every ``v`` in its box ``[low, high]``.

    ``big_m`` relaxes the row by ``bound·(1 - on)`` and needs ``bound`` at least
    ``max_box(coef·v) - rhs``; ``hull`` disaggregates ``v`` into an "off" and an "on" copy and
    needs no bound at all. ``bound`` is optional: given, ``big_m`` (the default) is picked; absent,
    ``big_m`` is not eligible and the hull is.
    """

    items: SetExpr
    coef: ParamRef
    rhs: Expr
    low: ParamRef
    high: ParamRef
    bound: Expr
    on: Expr
    v: VarRef


class Cardinality(Structure, core="Cardinality"):
    """At most ``k`` members of ``x`` are nonzero: ``chosen[i] = 0 ⇒ x[i] = 0``, ``Σ chosen ≤ k``.

    ``bound`` is optional: a bound on each ``|x[i]|``, a promise the caller's model keeps. Given,
    ``big_m`` (the default) states ``-bound·chosen ≤ x ≤ bound·chosen``. An unbounded ``x`` has no
    MILP formulation at all; ``native`` states each implication as an indicator, which the solver
    enforces, and is picked where the bound is absent and the solver enforces indicators.
    """

    items: SetExpr
    k: Expr
    bound: ParamRef
    x: VarRef
    chosen: VarRef

    def promise(self, m: Model) -> None:
        x, bound = self.x, self.bound
        m.add(m.forall(self.items, lambda i: x[i] <= bound[i]))
        m.add(m.forall(self.items, lambda i: x[i] >= -bound[i]))
