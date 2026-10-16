"""The standard structure library (§11) — reusable structures, and the design's test battery.

Every entry exercises some mechanism of the module system, and every entry offers a ``sample``
instance generator so its projection contract can be checked with
:func:`~einheit.form.verify.verify_realizations`.

* Tier A, expression-level helpers: :mod:`einheit.form.library.expressions`.
* Tier B, combinatorial cores: :mod:`einheit.form.library.combinatorial`.
* Tier C, planning blocks: :mod:`einheit.form.library.planning`.
* Tier D, a domain showcase: :mod:`einheit.form.library.showcase`.
"""

from __future__ import annotations

from einheit.form.library.combinatorial import (
    Assignment,
    Circuit,
    Knapsack,
    NetworkFlow,
    ShortestPath,
)
from einheit.form.library.expressions import (
    Abs,
    Cardinality,
    Distance,
    Implication,
    IndexedImplication,
    PiecewiseLinear,
)
from einheit.form.library.planning import FacilityLocation, LotSizing, SetCover, SetPartition
from einheit.form.library.showcase import BestSubsetSelection

__all__ = [
    "Abs",
    "Assignment",
    "BestSubsetSelection",
    "Cardinality",
    "Circuit",
    "Distance",
    "FacilityLocation",
    "Implication",
    "IndexedImplication",
    "Knapsack",
    "LotSizing",
    "NetworkFlow",
    "PiecewiseLinear",
    "SetCover",
    "SetPartition",
    "ShortestPath",
]
