"""Planning blocks (§11.3, Tier C) — the formulations a planning model is assembled from.

* :class:`FacilityLocation` — open facilities and serve every customer from open ones, within
  capacity: the aggregated and the disaggregated linking, equal as MIPs and far apart as LPs.
* :class:`LotSizing` — make to meet demand over ordered periods, paying a setup in every period
  that makes anything: the standard formulation and the facility-location reformulation, the
  ``(l, S)`` inequalities as cuts, and Wagner-Whitin when no capacity binds. Its cost is a port
  per period, so the parent can weigh the periods apart.
* :class:`SetCover` and :class:`SetPartition` — pick subsets so every element is covered at least
  once, or exactly once.
"""

from __future__ import annotations

from einheit.form.structure import Structure
from einheit.form.symbolic import Expr, ParamRef, SetExpr, VarRef

__all__ = ["FacilityLocation", "LotSizing", "SetCover", "SetPartition"]


class FacilityLocation(Structure, core="FacilityLocation"):
    """Open facilities and serve every customer's ``demand`` from open ones, at least cost.

    ``serve[f, c]`` is the share of customer ``c``'s demand served from ``f`` over the allowed
    ``links``; the cost is each opened facility's ``fixed`` charge plus ``unit`` per unit served.
    Both formulations bound a facility's load by its ``capacity`` when open and by nothing
    otherwise, and differ in how serving is linked to opening: ``aggregated`` with one row per
    facility, ``disaggregated`` with ``serve[f, c] ≤ open[f]`` per link. The second LP relaxation
    is much tighter, so it is preferred while the instance can afford a row per link.
    """

    facilities: SetExpr
    customers: SetExpr
    links: SetExpr
    fixed: ParamRef
    capacity: ParamRef
    demand: ParamRef
    unit: ParamRef
    open: VarRef
    serve: VarRef
    total: Expr


class LotSizing(Structure, core="LotSizing"):
    """Make to meet ``demand`` over ordered periods; a period that makes anything pays ``setup``.

    ``rank`` orders the periods (any increasing numbers). Stock carried out of a period pays
    ``hold`` per unit, production pays ``unit`` per unit, and a period makes at most its
    ``capacity``. Everything made is used: the stock after the last period is zero. ``cost[t]``
    is period ``t``'s setup, production and holding cost, one epigraph per period.

    ``standard`` keeps a stock per period; ``facility_location`` splits production by the period
    it serves, whose LP relaxation is the convex hull when no capacity binds. The ``(l, S)``
    inequalities of the uncapacitated problem are valid for both and separate as cuts, and
    Wagner-Whitin's dynamic program solves the structure when every capacity is infinite.
    """

    periods: SetExpr
    rank: ParamRef
    demand: ParamRef
    setup: ParamRef
    hold: ParamRef
    unit: ParamRef
    capacity: ParamRef
    make: VarRef
    on: VarRef
    cost: VarRef


class SetCover(Structure, core="SetCover"):
    """Pick ``subsets`` of least total ``weight`` so every element is in at least one."""

    elements: SetExpr
    subsets: SetExpr
    members: SetExpr
    weight: ParamRef
    pick: VarRef
    total: Expr


class SetPartition(Structure, core="SetPartition"):
    """Pick ``subsets`` of least total ``weight`` so every element is in exactly one."""

    elements: SetExpr
    subsets: SetExpr
    members: SetExpr
    weight: ParamRef
    pick: VarRef
    total: Expr
