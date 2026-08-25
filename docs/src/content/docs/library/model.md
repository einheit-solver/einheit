---
title: Building a model
description: The Lp struct, the CSC layout, and the fluent LpBuilder — construct a model without a file.
sidebar:
  order: 3
---

You do not need an MPS file. `Lp` is a plain struct you can fill in yourself, and `LpBuilder` is a
fluent front end that does the CSC packing and validation for you.

## The `Lp` struct

```rust
pub struct Lp {
    pub name: String,
    pub sense: Sense,            // Minimize | Maximize

    // Objective:  cᵀx + c₀
    pub obj: Vec<f64>,           // length n
    pub obj_offset: f64,

    // Constraint matrix A, COLUMN-MAJOR (CSC)
    pub col_ptr: Vec<usize>,     // length n + 1, non-decreasing
    pub row_idx: Vec<usize>,     // length nnz
    pub val: Vec<f64>,           // length nnz

    // Bounds
    pub col_lower: Vec<f64>,     // length n
    pub col_upper: Vec<f64>,     // length n
    pub row_lower: Vec<f64>,     // length m
    pub row_upper: Vec<f64>,     // length m

    pub col_type: Vec<VarType>,  // length n — Continuous | Integer | Binary
    pub col_names: Vec<String>,  // length n
    pub row_names: Vec<String>,  // length m
}
```

Everything is one canonical form: `row_lower ≤ A x ≤ row_upper`, `col_lower ≤ x ≤ col_upper`. Use
`f64::INFINITY` / `f64::NEG_INFINITY` for missing bounds; an equality row sets
`row_lower == row_upper`.

The accessors `num_cols()`, `num_rows()`, and `nnz()` read these lengths back, and
`has_integer_vars()` is what CLI auto-detection routes on.

### The CSC layout

For column `j`, its nonzeros are `row_idx[col_ptr[j]..col_ptr[j + 1]]` paired with the matching
`val` entries.

```text
        row 0  row 1
col x     1      1        col_ptr = [0, 2, 4]
col y     1      3        row_idx = [0, 1, 0, 1]
                          val     = [1, 1, 1, 3]
```

Column-major is not incidental — the simplex prices columns and FTRANs a column per iteration, so
this is the layout the hot loops want.

## By hand

```rust
use einheit_lp::model::{Lp, Sense, VarType};
use einheit_lp::simplex::{Options, solve};
use einheit_lp::solution::Status;

// maximize 3x + 2y  s.t.  x + y ≤ 4,  x + 3y ≤ 6,  x, y ≥ 0   →  12 at (4, 0)
let lp = Lp {
    name: "demo".to_string(),
    sense: Sense::Maximize,
    obj: vec![3.0, 2.0],
    obj_offset: 0.0,
    col_ptr: vec![0, 2, 4],
    row_idx: vec![0, 1, 0, 1],
    val: vec![1.0, 1.0, 1.0, 3.0],
    col_lower: vec![0.0, 0.0],
    col_upper: vec![f64::INFINITY, f64::INFINITY],
    row_lower: vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
    row_upper: vec![4.0, 6.0],
    col_type: vec![VarType::Continuous; 2],
    col_names: vec!["x".to_string(), "y".to_string()],
    row_names: vec!["c1".to_string(), "c2".to_string()],
};

let sol = solve(&lp, &Options::default());
assert_eq!(sol.status, Status::Optimal);
assert!((sol.objective - 12.0).abs() < 1e-9);
```

Invariants to hold to:

- `obj`, `col_lower`, `col_upper`, `col_type`, `col_names` all have length `n`.
- `row_lower`, `row_upper`, `row_names` all have length `m`.
- `col_ptr` has length `n + 1` and is non-decreasing; `row_idx` and `val` have length `nnz`.
- No column may have `lower > upper`, and no row may have `row_lower > row_upper` — an empty
  interval is a malformed model, not an infeasible one.

## With `LpBuilder`

The builder handles the CSC packing and validates on `build()`. Add variables (each returns an
opaque `VarRef`), reference them in constraints, then build.

```rust
use einheit_lp::builder::LpBuilder;
use einheit_lp::model::Sense;
use einheit_lp::simplex::{Options, solve};

let mut b = LpBuilder::new().named("demo");
b.sense(Sense::Maximize);

let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);

b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);

let lp = b.build().expect("well-formed model");
let sol = solve(&lp, &Options::default());
```

`add_var(name, obj, lower, upper)` numbers variables `0, 1, …` in the order added, and
`VarRef::index()` gives that column position.

`build()` returns `Result<Lp, BuildError>` and rejects:

- a constraint referencing a `VarRef` from a **different** builder;
- any variable or constraint whose `lower > upper`.

An `objective_offset(c₀)` setter adds the constant term.

## Integer variables

Set `col_type` to `VarType::Integer` or `VarType::Binary` to declare integrality.

```rust
pub enum VarType { Continuous, Integer, Binary }
```

The LP engine reads it but does not act on it — `simplex::solve` solves the **relaxation**, treating
an integer column as a bounded continuous one. `Lp::has_integer_vars()` is what CLI auto-detection
reads. Mixed-integer optimization itself is experimental and coming soon; see
[MILP support](/einheit/milp/).

A `Binary` column carries the declared box `[0, 1]` in `col_lower`/`col_upper`; the type is the
declaration, the bounds are still where the box lives.

## Reading a model instead

```rust
use einheit_lp::{lp_format::parse_lp, mps::parse_mps};

let lp = parse_mps(&std::fs::read_to_string("model.mps")?)?;
let lp = parse_lp(&std::fs::read_to_string("model.lp")?)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Both produce the same `Lp`, so nothing downstream needs to know which reader ran. See
[Input formats](/einheit/formats/mps/).
