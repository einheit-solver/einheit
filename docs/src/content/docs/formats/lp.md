---
title: CPLEX LP
description: The human-readable algebraic format — sections, aliases, bounds, and integrality.
sidebar:
  order: 2
---

LP format is the human-readable algebraic sibling of [MPS](/formats/mps/): an objective and
constraints written as linear expressions rather than tables of coefficients.

Einheit reads the common CPLEX / Gurobi subset and produces the **same** canonical model
`parse_mps` does — two-sided ranged rows, bounded columns, CSC — so the two readers are
interchangeable and nothing downstream needs to know which one ran.

A file is read as LP format when its extension is `.lp` (case-insensitive). Everything else,
including `.mps`, goes to the MPS reader.

## A complete example

```text
\ A comment.
Maximize
  obj: 3 x + 2 y

Subject To
  c1: x + y <= 4
  c2: x + 3 y <= 6

Bounds
  0 <= x <= 10
  y >= 0

General
  x

End
```

## Sections and their aliases

| Section | Accepted spellings |
| --- | --- |
| Objective | `Maximize`, `Maximise`, `Max`, `Minimize`, `Minimise`, `Min` |
| Constraints | `Subject To`, `Subj To`, `st`, `s.t.` |
| Bounds | `Bounds`, `Bound` |
| Integers | `General`, `Generals`, `Gen`, `Integer`, `Integers` |
| Binaries | `Binary`, `Binaries`, `Bin` |
| End | `End` |

All are matched case-insensitively.

## Objective

```text
Minimize
  obj: 2 x1 + 3 x2
```

The label (`obj:`) is optional. The sense comes from the section keyword — there is no separate
sense directive as in MPS.

## Constraints

```text
Subject To
  c1: x1 + x2 <= 4
  c2: 3 x1 - 2 x2 >= -1
  c3: x1 + x2 + x3 = 10
```

`<=`, `>=`, and `=` all collapse into the canonical two-sided form. Labels are optional; an
unlabelled row is named `c1`, `c2`, … automatically.

**Ranged constraints** are written with two relations on one line:

```text
  c4: 1 <= x1 + x2 <= 4
  c5: 10 >= x3 + x4 >= 2
```

Both relations must point the **same** direction — a mixed `1 <= expr >= 4` is rejected as
malformed rather than guessed at.

## Bounds

```text
Bounds
  0 <= x <= 10      \ a box
  y >= 0            \ lower only
  z <= 5            \ upper only
  w free            \ (-inf, +inf)
```

A variable that appears in the model but not in `Bounds` takes the LP-format default of
`[0, +∞)` — an unstated lower bound is `0`, an unstated upper bound is `+∞`. A double bound must be
written `lo <= x <= hi`; anything else in that shape is rejected as malformed.

## Integrality

```text
General
  x  y

Binary
  z
```

- `General` / `Integer` records the listed columns as **integer**.
- `Binary` records them as **binary** and boxes them to `[0, 1]`.

:::note
As with MPS, integrality is *captured* into the model's type vector but does not otherwise change
the column's bounds — so `einheit lp` still solves the byte-identical relaxation. It is also what
[auto-detection](/cli/#auto-detection) routes on.
:::

## Errors

Line-tagged, exactly like the MPS reader:

```console
$ einheit lp broken.lp
einheit lp: LP parse error (line 7): expected a relational operator
```

```rust
use einheit::lp_format::{LpError, parse_lp};

match parse_lp(text) {
    Ok(lp) => { /* … */ }
    Err(LpError { message, line }) => eprintln!("{message} at {line:?}"),
}
```

`LpError` implements `Display` and `std::error::Error`, mirroring `MpsError` field for field.

A model with a constraint matrix entry above `1e15` in absolute value parses but is not solved,
as for an [MPS file](/formats/mps/#coefficients-above-1e15).

## What is not supported

- **SOS sections**, **quadratic terms**, **indicator constraints**, **lazy constraint** blocks, and
  **semi-continuous** declarations.
