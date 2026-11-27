---
title: MPS
description: The MPS subset Einheit reads — sections, row senses, bound types, ranges, integrality markers, and indicator constraints.
sidebar:
  order: 1
---

MPS is the format MIPLIB and Netlib ship in, and it is what Einheit reads for any file whose
extension is not `.lp`. A gzipped file (`afiro.mps.gz`) is read as it is, without unpacking it
first.

## Two record layouts, chosen automatically

MPS has two: **free-form**, where every record is split on ASCII whitespace, and **fixed**, where
the classic column positions decide the fields. Modern exporters (MIPLIB, HiGHS) write free-form;
the Netlib set needs fixed.

The reader defaults to `auto`, which tries free-form and falls back to fixed when that fails, so
both read without you saying which is which. Pass `--mps-format free` or `--mps-format fixed` to
pin one — worth doing when a file is ambiguous enough that the fallback picks the layout you did
not intend.

```console
$ einheit lp model.mps      # explicitly MPS
$ einheit model.mps         # also MPS; an integer model is solved as a MIP
```

## Sections

```text
NAME  ROWS  COLUMNS  RHS  RANGES  BOUNDS  ENDATA
```

plus `OBJSENSE`, in either form:

```text
OBJSENSE
    MAXIMIZE
```

```text
OBJSENSE MAXIMIZE
```

`MAX` and `MIN` are accepted as aliases of `MAXIMIZE` / `MINIMIZE`. The default is **minimize**.

An `INDICATORS` section is read as well; see [Indicators](#indicators).

## Row senses

| Sense | Meaning | Becomes |
| --- | --- | --- |
| `N` | Free row | The **first** `N` row is the objective; further `N` rows are ignored. |
| `L` | `≤` | `−∞ ≤ row ≤ rhs` |
| `G` | `≥` | `rhs ≤ row ≤ +∞` |
| `E` | `=` | `rhs ≤ row ≤ rhs` |

## Ranges

A `RANGES` entry turns a one-sided row into a two-sided one. Given `rhs` and range value `r`:

| Row sense | Resulting interval |
| --- | --- |
| `L` | `[rhs − |r|, rhs]` |
| `G` | `[rhs, rhs + |r|]` |
| `E`, `r ≥ 0` | `[rhs, rhs + r]` |
| `E`, `r < 0` | `[rhs + r, rhs]` |

## Bound types

| Type | Effect |
| --- | --- |
| `UP` | Upper bound |
| `LO` | Lower bound |
| `FX` | Fixed — lower = upper |
| `FR` | Free — `(−∞, +∞)` |
| `MI` | Lower bound `−∞` |
| `PL` | Upper bound `+∞` |
| `BV` | Binary — box `[0, 1]`, and marks the column **binary** |
| `UI` | Integer upper bound — marks the column **integer** |
| `LI` | Integer lower bound — marks the column **integer** |

## Integrality

Integrality is **captured**, from either source:

- a column inside a `MARKER` `INTORG` / `INTEND` block;
- a column given a `BV`, `UI`, or `LI` bound.

```text
COLUMNS
    M1  'MARKER'  'INTORG'
    x   COST  -1.0   CAP  1.0
    M2  'MARKER'  'INTEND'
```

:::note[A marker integer with no bound record is binary]
An integer column inside a marker block that no `BOUNDS` record touches has the domain `[0, 1]`.
This is the convention MIPLIB publishes its instances under, and the one SCIP and HiGHS read. Any
bound record for the column switches it to the ordinary `[0, +∞)` default before the record
applies: `LO 3` gives `[3, +∞)`, and `PL` keeps an integer unbounded above. Every other bound is
unchanged by integrality. The writer emits `PL` for an integer column that is unbounded above, so
a model written and read back keeps its domains.

It is also what [CLI auto-detection](/cli/#auto-detection) routes on, and because detection
reads the *parsed* columns, an `INTORG` string sitting in a comment cannot fool it.
:::

## Indicators

An `INDICATORS` section, the extension CPLEX defined and MIPLIB 2017 uses, makes a row hold only
where a binary column takes a stated value:

```text
INDICATORS
 IF CAP2 Z 0
```

Each record is `IF <row> <column> <value>`, where the row is declared in `ROWS`, the column is
binary (integer, bounds within `[0, 1]`), and the value is `0` or `1`. The record above means the
row `CAP2` holds where `Z = 0`; where `Z = 1` it does not constrain the model. Each row can be named
by one record only.

An indicator row is not a linear row, so it leaves the model's rows and becomes one of its indicator
constraints, which the MILP search enforces.

- The CLI reads the section with or without the `mip` command: `einheit model.mps` routes a file
  with indicators to the MILP search.
- In the library, `einheit::model::parse_mps_model` returns the model with its indicators, and
  `einheit::mip::solve_model` solves it. `parse_mps` refuses a file with the section, because a
  linear model cannot hold an indicator.

## A complete example

```text
NAME          demo
ROWS
 N  COST
 L  CAP
COLUMNS
    X         COST      -1.0       CAP       1.0
RHS
    R         CAP        4.0
BOUNDS
 UP BND       X         10.0
ENDATA
```

Minimize `−x` subject to `x ≤ 4` and `0 ≤ x ≤ 10` — optimum `−4` at `x = 4`.

## Errors

Parse errors are **line-tagged**:

```console
$ einheit lp broken.mps
einheit lp: MPS parse error (line 3): unknown row sense `X` (expected N/L/G/E)
```

From the library, the error type carries a message and, when known, the 1-based source line:

```rust
use einheit::mps::{MpsError, parse_mps};

match parse_mps(text) {
    Ok(lp) => { /* … */ }
    Err(MpsError { message, line }) => eprintln!("{message} at {line:?}"),
}
```

`MpsError` implements `Display` (which includes the line) and `std::error::Error`.

### Coefficients above 1e15

A model whose constraint matrix has an entry above `1e15` in absolute value parses, but einheit
refuses to solve it. In double precision such an entry has no digits below its units, so a row
that mixes it with entries near one cannot be solved to the solver's tolerances, and any status
reported on it could be wrong. The command exits with an error before the solve starts:

```console
$ einheit lp huge.mps
einheit lp: cannot solve huge.mps: the constraint matrix has 21 entries with |value| in [4.95138e16, 2.3148e18], above the limit 1e15; a model with such coefficients cannot be solved reliably, so rescale it
```

The Python `einheit.solve` raises `ValueError` on such a model. A library caller checks a model
with `einheit::model::check_matrix_values` before solving it.

## What is not supported

- **SOS sets** and **quadratic objective sections** — not read.
- **Comment conventions beyond the standard `*` line** — not interpreted.

The [CPLEX LP format](/formats/lp/) is read too, and both readers produce the same model.
