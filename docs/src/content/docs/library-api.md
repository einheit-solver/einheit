---
title: Library API
description: Use the solver from Rust through the einheit umbrella crate — parse, solve, and build a model with the einheit::lp API.
---

The solver is available as a Rust library through the **`einheit`** umbrella crate, which re-exports
the LP engine as the **`einheit::lp`** module. Add it to a project that vendors the
[repository](https://github.com/Dniskk/einheit) (it is not yet on crates.io):

```toml
[dependencies]
einheit = { path = "../einheit/crates/einheit" }
```

Everything below lives under `einheit::lp` — `einheit::lp::{model, mps, simplex, solution}`. (The
engine's own crate is `lp-einheit`; `einheit::lp` is the public path you import.)

## The shape of the API

Three pieces cover the whole flow:

- `lp::model::Lp` — a linear program in sparse column-major (CSC) form. The **problem model**
  everything shares.
- `lp::mps::parse_mps` — parse the text of an [MPS file](../input-format/) into an `Lp`.
- `lp::simplex::solve` — solve an `Lp`, returning a `lp::solution::Solution` (a `Status` plus the
  objective, primal point, and iteration count).

The full signatures and field docs are in the **API reference (rustdoc)** (sidebar).

## Parse a file and solve it

The common path — read an MPS file from disk, solve it, inspect the result:

```rust
use einheit::lp::mps::parse_mps;
use einheit::lp::simplex::{solve, Options};
use einheit::lp::solution::Status;

fn run(path: &str) -> std::io::Result<()> {
    let text = std::fs::read_to_string(path)?;
    let lp = parse_mps(&text).expect("valid MPS");

    let solution = solve(&lp, &Options::default());

    match solution.status {
        Status::Optimal => {
            println!("optimum = {:.6}", solution.objective);
            println!("x = {:?}", solution.x); // length lp.num_cols()
            println!("{} simplex iterations", solution.iters);
        }
        Status::Infeasible => println!("infeasible"),
        Status::Unbounded => println!("unbounded"),
        Status::IterationLimit => println!("no answer within the iteration cap"),
    }
    Ok(())
}
```

`solve` never panics on a well-formed model and never returns an error type: every outcome is a
`Status`. The objective is reported in the model's **original** sense (the solver minimizes
internally and converts back). `solution.x` holds the primal values and has length `lp.num_cols()`;
it is meaningful when the status is `Optimal`.

## Build a model directly

You do not need an MPS file — you can construct an `Lp` yourself. The matrix is **column-major
(CSC)**: for column `j`, its nonzeros are `row_idx[col_ptr[j]..col_ptr[j + 1]]` paired with the
matching `val` entries. This example builds

```text
maximize  3 x + 2 y
  s.t.    x +   y ≤ 4
          x + 3 y ≤ 6
          x, y ≥ 0
```

whose optimum is `12` at `(x, y) = (4, 0)`:

```rust
use einheit::lp::model::{Lp, Sense};
use einheit::lp::simplex::{solve, Options};
use einheit::lp::solution::Status;

let lp = Lp {
    name: "demo".to_string(),
    sense: Sense::Maximize,
    obj: vec![3.0, 2.0],
    obj_offset: 0.0,
    // Column-major A: column x = (row0:1, row1:1), column y = (row0:1, row1:3).
    col_ptr: vec![0, 2, 4],
    row_idx: vec![0, 1, 0, 1],
    val: vec![1.0, 1.0, 1.0, 3.0],
    // x, y ≥ 0, unbounded above.
    col_lower: vec![0.0, 0.0],
    col_upper: vec![f64::INFINITY, f64::INFINITY],
    // Both rows are ≤ : lower = −∞, upper = the right-hand side.
    row_lower: vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
    row_upper: vec![4.0, 6.0],
    col_names: vec!["x".to_string(), "y".to_string()],
    row_names: vec!["c1".to_string(), "c2".to_string()],
};

let solution = solve(&lp, &Options::default());
assert_eq!(solution.status, Status::Optimal);
assert!((solution.objective - 12.0).abs() < 1e-9);
```

A few invariants worth knowing when you build a model by hand:

- `obj`, `col_lower`, `col_upper`, `col_names` all have length `n` (the number of columns);
  `row_lower`, `row_upper`, `row_names` all have length `m` (the number of rows).
- `col_ptr` has length `n + 1` and is non-decreasing; `row_idx` and `val` have length `nnz`.
- Use `f64::INFINITY` / `f64::NEG_INFINITY` for missing bounds. A `=` row sets
  `row_lower == row_upper`.
- The convenience accessors `Lp::num_cols`, `Lp::num_rows`, and `Lp::nnz` read these lengths back.

## Tuning the solve

`Options` carries the solve tolerances and the iteration cap; `Default` matches the reference
solvers (HiGHS/SCIP use `1e-7` simplex tolerances):

```rust
use einheit::lp::simplex::Options;

let opts = Options {
    feasibility_tol: 1e-7,
    optimality_tol: 1e-7,
    max_iters: 1_000_000,
};
# let _ = opts;
```

If the solve reaches `max_iters` before a conclusion it returns `Status::IterationLimit` — a "no
answer within limits" signal, not a proof of anything.

## Handling malformed input

`parse_mps` returns `Result<Lp, MpsError>`. An `MpsError` carries a human-readable `message` and,
when known, the 1-based source `line`:

```rust
use einheit::lp::mps::parse_mps;

let bad = "NAME demo\nROWS\n X bad\nENDATA\n";
match parse_mps(bad) {
    Ok(lp) => println!("parsed {} cols", lp.num_cols()),
    Err(e) => eprintln!("{e}"), // Display includes the line number, e.g. "(line 3)"
}
```

See [Input format (MPS)](../input-format/) for exactly which MPS subset the parser accepts.
