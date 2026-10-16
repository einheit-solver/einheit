"""Notebook display: what a model, a data-gap report, a bind, a flat model, a solution and a
verification report show as HTML (``_repr_html_``).

Each object's ``_repr_html_`` calls one function here, so the look is defined once. Everything shown
is read from the object's public attributes, and every value is escaped. Long tables show their
first rows and say how many there are.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from einheit.form._core import DataDemand, DataGapReport
    from einheit.form.bind import Instance
    from einheit.form.flat import FlatModel
    from einheit.form.model import Model
    from einheit.form.solve import Solution
    from einheit.form.verify import VerificationReport

__all__ = [
    "demand_html",
    "flat_html",
    "instance_html",
    "model_html",
    "report_html",
    "solution_html",
    "verification_html",
]

MAX_ROWS = 20
"""Rows a table shows before it says how many more there are."""

_STYLE = (
    "<style>.ef table{border-collapse:collapse;margin:4px 0}"
    ".ef td,.ef th{border:1px solid rgb(136 136 136 / 27%);padding:2px 8px;text-align:left;"
    "font-family:monospace}"
    ".ef .ok{color:#2a7}.ef .bad{color:#c33}.ef .muted{opacity:.7}</style>"
)


def _e(value: object) -> str:
    return html.escape(str(value))


def _element(value: object) -> str:
    if isinstance(value, tuple):
        parts: tuple[object, ...] = value  # pyright: ignore[reportUnknownVariableType]
        return ",".join(_element(p) for p in parts)
    return str(value)


def _table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    rows = list(rows)
    shown = rows[:MAX_ROWS]
    body = "".join(
        "<tr>" + "".join(f"<td>{_e(cell)}</td>" for cell in row) + "</tr>" for row in shown
    )
    more = f"<p class='muted'>… and {len(rows) - MAX_ROWS} more</p>" if len(rows) > MAX_ROWS else ""
    header = "<tr>" + "".join(f"<th>{_e(h)}</th>" for h in head) + "</tr>"
    return f"<table>{header}{body}</table>{more}"


def _block(title: str, *parts: str) -> str:
    return f"{_STYLE}<div class='ef'><b>{_e(title)}</b>{''.join(parts)}</div>"


def _line(text: str, cls: str = "") -> str:
    return f"<p class='{cls}'>{text}</p>" if cls else f"<p>{text}</p>"


def _status(ok: bool, text: str) -> str:
    return _line(_e(text), "ok" if ok else "bad")


def demand_html(demand: DataDemand) -> str:
    """What the model needs from data: its sets and its parameters."""
    sets = _table(
        ("set", "kind", "axes", "parent"),
        ((s.name, s.kind, " x ".join(s.axes), s.parent or "") for s in demand.sets),
    )
    params = _table(
        ("parameter", "index", "dtype", "coverage", "default"),
        (
            (p.name, p.index, p.dtype, p.coverage, "yes" if p.has_default else "")
            for p in demand.params
        ),
    )
    return _block("Data demand", sets, params)


def model_html(model: Model) -> str:
    """A model: its name, fingerprint, statements and attached structures, and its data demand."""
    head = _line(
        f"fingerprint <code>{_e(model.fingerprint()[:16])}…</code>, {len(model.roots)} statement(s)"
    )
    try:
        demand = demand_html(model.demand())
    except Exception as error:
        demand = _line(_e(f"the model does not check: {error}"), "bad")
    return _block(f"Model {model.name!r}", head, demand)


def report_html(report: DataGapReport) -> str:
    """A data-gap report: whether the data binds, and every gap."""
    if report.ok:
        parts = [_status(True, f"the data binds ({report.mode})")]
        if report.unused:
            parts.append(_line(_e("unused: " + ", ".join(report.unused)), "muted"))
        return _block("Data-gap report", *parts)
    parts = [_status(False, f"the data does not bind ({report.mode})")]
    if report.missing_sets:
        parts.append(_table(("missing set",), ((s,) for s in report.missing_sets)))
    if report.missing_params:
        parts.append(
            _table(
                ("parameter", "missing keys"),
                (
                    (name, ", ".join(_element(k) for k in keys) or "(scalar)")
                    for name, keys in report.missing_params
                ),
            )
        )
    if report.membership_errors:
        parts.append(
            _table(
                ("membership", "set", "element", "source"),
                ((v.kind, v.set, _element(v.element), v.source) for v in report.membership_errors),
            )
        )
    if report.dtype_errors:
        parts.append(
            _table(
                ("leaf", "key", "value", "expected"),
                (
                    (v.leaf, "" if v.key is None else _element(v.key), v.value, v.expected)
                    for v in report.dtype_errors
                ),
            )
        )
    if report.unrealizable:
        parts.append(
            _table(
                ("instance", "formulation", "lacks"),
                (
                    (instance, formulation, ", ".join(lacks))
                    for instance, entries in report.unrealizable
                    for formulation, lacks in entries
                ),
            )
        )
    return _block("Data-gap report", *parts)


def flat_html(flat: FlatModel) -> str:
    """A flat model: its size, and its first columns and rows."""
    integers = sum(1 for c in flat.columns if c.vtype != "cont")
    head = _line(
        _e(
            f"{flat.sense} over {flat.num_cols} column(s) ({integers} integer), "
            f"{flat.num_rows} row(s), {len(flat.indicators)} indicator(s)"
        )
    )
    columns = _table(
        ("column", "lb", "ub", "type"), ((c.name, c.lb, c.ub, c.vtype) for c in flat.columns)
    )
    rows = _table(
        ("row", "lo", "hi", "entries"), ((r.name, r.lo, r.hi, len(r.coeffs)) for r in flat.rows)
    )
    return _block("Flat model", head, columns, rows)


def instance_html(instance: Instance) -> str:
    """A bind: the flat model's size, what realized each structure, and the report."""
    flat = instance.flat
    head = _line(
        _e(f"{flat.num_cols} column(s), {flat.num_rows} row(s), bound in {instance.mode} mode")
    )
    picks = _table(
        ("instance", "formulation", "why", "relaxes"),
        ((p.instance, p.formulation, p.reason, "yes" if p.relaxes else "") for p in instance.picks),
    )
    return _block(
        "Bound model", head, picks if instance.picks else "", report_html(instance.report)
    )


def solution_html(solution: Solution) -> str:
    """A solution: its status and objective, what realized each structure, what ran, the notes
    and the values."""
    proven = solution.status == "optimal"
    status = _status(
        proven or solution.status == "feasible",
        f"{solution.status}"
        + ("" if solution.objective is None else f", objective {solution.objective:g}"),
    )
    parts = [status]
    if solution.realization:
        parts.append(_table(("instance", "realized by"), sorted(solution.realization.items())))
    if solution.ran:
        parts.append(
            _table(
                ("algorithm", "version", "einheit's own"),
                ((r.id, r.version, "yes" if r.builtin else "no") for r in solution.ran),
            )
        )
    if solution.cuts:
        parts.append(_line(_e(f"{solution.cuts} cut(s) added")))
    parts.extend(_line(_e(note), "muted") for note in solution.notes)
    nonzero = [(name, f"{value:g}") for name, value in solution.values.items() if value != 0.0]
    if nonzero:
        parts.append(_table(("column", "value"), nonzero))
    return _block("Solution", *parts)


def verification_html(report: VerificationReport) -> str:
    """A projection-contract check: what was checked, and every mismatch."""
    parts = [_status(report.ok, report.summary())]
    if report.mismatches:
        parts.append(
            _table(
                ("sample", "direction", "what"),
                (
                    (
                        m.sample,
                        " ".join(f"{w:+d}·{c}" if w else c for c, w in m.direction),
                        m.what,
                    )
                    for m in report.mismatches
                ),
            )
        )
    return _block(f"Projection contract of {report.structure}", *parts)
