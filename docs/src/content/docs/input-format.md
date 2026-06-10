---
title: Input format (MPS)
description: The MPS subset lp einheit reads — sections, row senses, bound types, OBJSENSE, and how it maps to the problem model.
---

lp einheit reads the **MPS** format — the format the standard LP/MIP benchmark corpora
([MIPLIB](https://miplib.zib.de/), [Netlib](https://www.netlib.org/lp/)) ship in. The reader is
**free-form**: every record is split on ASCII whitespace into tokens, so it reads both the
column-aligned classic files and the looser modern exports with one code path. Lines starting with
`*` are comments; blank lines are skipped.

## A complete example

```text
NAME          DEMO
OBJSENSE
    MAXIMIZE
ROWS
 N  profit
 L  c1
 L  c2
COLUMNS
    x         profit         3.0   c1             1.0
    x         c2             1.0
    y         profit         2.0   c1             1.0
    y         c2             3.0
RHS
    rhs       c1             4.0   c2             6.0
ENDATA
```

This is `maximize 3x + 2y` subject to `x + y ≤ 4` and `x + 3y ≤ 6` with `x, y ≥ 0` — optimum `12` at
`(4, 0)`. With no `BOUNDS` section the variables default to `[0, +∞)`.

## Sections

In order: `NAME`, optional `OBJSENSE`, `ROWS`, `COLUMNS`, `RHS`, optional `RANGES`, optional
`BOUNDS`, `ENDATA`.

### `OBJSENSE` (optional)

Sets the optimization sense. Two equivalent forms are accepted, both case-insensitive, and `MAX` /
`MIN` are accepted as aliases of `MAXIMIZE` / `MINIMIZE`:

```text
OBJSENSE
    MAXIMIZE
```

```text
OBJSENSE MAXIMIZE
```

When absent, the sense **defaults to minimize** (the Netlib/MIPLIB convention).

### `ROWS`

Declares each constraint and its sense:

| Code | Meaning |
| --- | --- |
| `N` | free row — the **first `N` row is the objective**; any further `N` rows are ignored |
| `L` | `≤` (less-than-or-equal) |
| `G` | `≥` (greater-than-or-equal) |
| `E` | `=` (equal) |

### `COLUMNS`

The sparse `A` entries and objective coefficients, column by column: each data line names a column
and one or two `row value` pairs. Integer blocks delimited by `MARKER` `INTORG` / `INTEND` are
recognized so files with integer columns parse — but **integrality is dropped**: lp einheit solves
the LP relaxation, so an integer column becomes a bounded continuous one. (See
[limitations & roadmap](../limitations-and-roadmap/).)

### `RHS`

Right-hand sides per row. The objective row's RHS becomes the constant objective term, negated by
the standard MPS convention (`obj = cᵀx − rhs_obj`).

### `RANGES` (optional)

Turns a single-sided row into a two-sided **ranged** row, giving a constraint both a lower and an
upper bound.

### `BOUNDS` (optional)

Per-variable bounds. Without a `BOUNDS` entry a variable defaults to `[0, +∞)`.

| Type | Effect |
| --- | --- |
| `UP` | set upper bound |
| `LO` | set lower bound |
| `FX` | fix the variable (lower = upper) |
| `FR` | free (`−∞, +∞`) |
| `MI` | lower bound `−∞` |
| `PL` | upper bound `+∞` (the default) |
| `BV` | binary `{0, 1}` (treated as the continuous box `[0, 1]` here) |
| `UI` | integer upper bound (integrality dropped) |
| `LI` | integer lower bound (integrality dropped) |

## How it maps to the model

Every row and column collapses onto the uniform two-sided form
`row_lower ≤ Aᵢx ≤ row_upper` / `col_lower ≤ xⱼ ≤ col_upper` (a `=` row sets both equal; a one-sided
row sets the other side to ±∞). No tightening or scaling happens during parsing — the parser's only
job is faithful translation. The result is the `Lp` you can also build by hand; see the
[Library API](../library-api/).

## Errors

Malformed input — an unknown section, a bad numeric field, a reference to an undeclared row or column
— fails with a **line-tagged** parse error rather than a silent misread, e.g.
`MPS parse error (line 3): unknown row sense \`X\` (expected N/L/G/E)`.

## What's not supported

The **CPLEX LP** format (the human-readable algebraic `obj: 2 x1 + 3 x2` form) is on the
[roadmap](../limitations-and-roadmap/) but **not implemented** — the benchmark corpora ship as MPS, so
MPS came first.
