"""The flat model — a bound model with every binder expanded: columns, rows, one objective.

This is what the solver consumes. The Rust core produces it (``einheit.form._core``, the
architecture page ``bind``), and its layout is deterministic:

* **columns** — every ``VarDecl`` and ``Port`` reachable from what the selection leaves, in
  canonical (post-order) node order, each over its whole index set in the set's member order;
* **rows** — the constraint roots in the order they were added; a family's rows follow its
  domain's member order. A row is ``lo ≤ Σ coef·col ≤ hi`` with its coefficients sorted by column
  and exact zeros dropped. A row whose terms all cancel is kept;
* **indicators** — a constraint whose body is an indicator is ``x[col] = active ⇒ row``, in the
  same order and naming as rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from einheit.form.data import Elem, element_text

__all__ = ["Column", "FlatModel", "FlatSolution", "Indicator", "Row", "Sense", "VarType"]

VarType = Literal["cont", "int", "bin"]
Sense = Literal["min", "max"]


@dataclass(frozen=True, slots=True)
class Column:
    """One decision variable of the flat model."""

    name: str
    var: str
    key: Elem
    lb: float
    ub: float
    vtype: VarType


@dataclass(frozen=True, slots=True)
class Row:
    """One linear constraint ``lo ≤ Σ coef·x[col] ≤ hi``."""

    name: str
    coeffs: tuple[tuple[int, float], ...]
    lo: float
    hi: float
    family: str = ""
    """The constraint (or family) the row comes from, by its full name — empty for a cut."""
    key: Elem = ()
    """The row's element in its family; ``()`` for a single constraint."""


@dataclass(frozen=True, slots=True)
class Indicator:
    """``x[column] = active ⇒ row``: a row that holds only where the binary column takes its
    active value. A consumer enforces it natively; it has no linear form without a bound."""

    column: int
    active: bool
    """``True``: the row holds where the column is 1; ``False``: where it is 0."""
    row: Row

    def switched_on(self, value: float) -> bool:
        """Whether the column's ``value`` (integral) switches the row on."""
        return round(value) == (1 if self.active else 0)


@dataclass(frozen=True, slots=True)
class FlatSolution:
    """A flat model solved by einheit: optimal, infeasible or unbounded, and on an
    optimum the objective and one value per column."""

    status: Literal["optimal", "infeasible", "unbounded"]
    objective: float | None
    x: tuple[float, ...]
    duals: tuple[float, ...] = ()
    """For an optimal relaxation, one dual per row of the relaxation written as a minimization:
    at the optimum no column's reduced cost ``c_j - Σ_r a_rj · y_r`` can improve it."""


@dataclass(frozen=True, slots=True)
class ObjectiveLevel:
    """A lexicographic objective level below the first: optimized after every level above it,
    with those held at their optima."""

    priority: int
    sense: Sense
    objective: tuple[tuple[int, float], ...]
    offset: float


@dataclass(frozen=True, slots=True)
class FlatModel:
    """A bound, fully expanded model — the input a solver reads."""

    columns: tuple[Column, ...]
    rows: tuple[Row, ...]
    sense: Sense
    objective: tuple[tuple[int, float], ...]
    offset: float
    indicators: tuple[Indicator, ...] = ()
    secondary: tuple[ObjectiveLevel, ...] = ()
    """The objective levels below the first, highest priority first; empty for a model with one
    objective priority. ``sense``, ``objective`` and ``offset`` are the first level."""

    def _repr_html_(self) -> str:
        from einheit.form.display import flat_html

        return flat_html(self)

    @property
    def num_cols(self) -> int:
        return len(self.columns)

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    def column(self, var: str, key: Elem = ()) -> int:
        """The column index of ``var[key]``; raises :class:`KeyError` when there is none."""
        for index, column in enumerate(self.columns):
            if column.var == var and column.key == key:
                return index
        raise KeyError(f"no column {var}[{element_text(key)}]")

    def objective_value(self, x: Sequence[float]) -> float:
        """The objective at the point ``x`` (one value per column)."""
        return self.offset + sum(coef * x[col] for col, coef in self.objective)

    def max_violation(self, x: Sequence[float]) -> float:
        """The largest bound or row violation at ``x`` — zero for a feasible point."""
        worst = 0.0
        for value, column in zip(x, self.columns, strict=True):
            worst = max(worst, column.lb - value, value - column.ub)
            if column.vtype != "cont":
                worst = max(worst, abs(value - round(value)))
        for row in self.rows:
            activity = sum(coef * x[col] for col, coef in row.coeffs)
            worst = max(worst, row.lo - activity, activity - row.hi)
        for indicator in self.indicators:
            if indicator.switched_on(x[indicator.column]):
                row = indicator.row
                activity = sum(coef * x[col] for col, coef in row.coeffs)
                worst = max(worst, row.lo - activity, activity - row.hi)
        return worst

    def solve(self, *, relax: bool = False, time_limit: float | None = None) -> FlatSolution:
        """This model solved by einheit in process, as it stands — no cut or column loop: by
        einheit-mip, or with ``relax`` its linear relaxation (every column continuous, indicators
        dropped) by einheit-lp. A solve stopped short of a proof raises
        :class:`~einheit.form.errors.SolverError`."""
        from einheit.form import _core

        def row(r: Row) -> tuple[str, list[tuple[int, float]], float, float, str, Elem]:
            return (r.name, list(r.coeffs), r.lo, r.hi, r.family, r.key)

        status, objective, x, duals = _core.solve_flat_model(
            columns=[(c.name, c.var, c.key, c.lb, c.ub, c.vtype) for c in self.columns],
            rows=[row(r) for r in self.rows],
            sense=self.sense,
            objective=list(self.objective),
            offset=self.offset,
            indicators=[(i.column, i.active, row(i.row)) for i in self.indicators],
            relax=relax,
            time_limit=time_limit,
        )
        return FlatSolution(
            cast("Literal['optimal', 'infeasible', 'unbounded']", status),
            objective,
            tuple(x),
            tuple(duals),
        )
