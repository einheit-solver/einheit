"""Domain showcase (§11.4, Tier D) — a whole model built from smaller structures.

* :class:`BestSubsetSelection` — least-absolute-deviation regression with at most ``k`` nonzero
  coefficients. Its sparsity is a :class:`~einheit.form.library.Cardinality` attached inside its
  own formulations, so its data demand is the nested structure's: a bound on each coefficient.
"""

from __future__ import annotations

from einheit.form.structure import Structure
from einheit.form.symbolic import Expr, ParamRef, SetExpr, VarRef

__all__ = ["BestSubsetSelection"]


class BestSubsetSelection(Structure, core="BestSubsetSelection"):
    """Fit ``target ≈ Σ value·beta`` over ``rows`` with at most ``k`` nonzero ``beta``.

    ``value[r, f]`` is the design matrix over its nonzero ``entries``; ``loss`` is the sum of
    absolute residuals. Both formulations attach :class:`Cardinality` over ``beta``, which needs a
    bound on each ``|beta[f]|``: ``bound`` is optional, and without it neither formulation is
    eligible. They differ in how the absolute residuals are written: ``epigraph`` bounds each by
    two rows, ``split`` writes the residual as a difference of two non-negative parts.
    """

    rows: SetExpr
    features: SetExpr
    entries: SetExpr
    value: ParamRef
    target: ParamRef
    k: Expr
    bound: ParamRef
    beta: VarRef
    loss: Expr
