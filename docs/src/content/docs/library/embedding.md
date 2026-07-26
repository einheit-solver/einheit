---
title: Embedding einheit-lp
description: Add the crate, parse a model, solve it, and read the result.
sidebar:
  order: 1
---

The LP engine is a plain Rust library with no required dependencies. Add it by path — nothing is
published to crates.io yet.

```toml
[dependencies]
# The umbrella crate: re-exports the LP engine as `einheit::lp`, plus the MIP engine.
einheit = { path = "../einheit/crates/einheit" }

# Or the engine alone, if you do not want the CLI or the MIP layer:
einheit-lp = { path = "../einheit/crates/einheit-lp" }
```

Both paths reach the same code. The examples here use `einheit_lp::…`; through the umbrella crate
the same items are at `einheit::lp::…`.

## The shape of the API

Four pieces cover the whole flow:

| Item | What it is |
| --- | --- |
| `model::Lp` | A linear program in sparse column-major (CSC) form. The model everything shares. |
| `mps::parse_mps` / `lp_format::parse_lp` | Readers. Both produce the same `Lp`. |
| `simplex::solve` | Solve an `Lp` under an `Options`. |
| `solution::Solution` | A `Status` plus the objective, primal point, counters, and diagnostics. |

## Parse and solve

```rust
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, solve};
use einheit_lp::solution::Status;

fn run(path: &str) -> std::io::Result<()> {
    let text = std::fs::read_to_string(path)?;
    let lp = parse_mps(&text).expect("valid MPS");

    let sol = solve(&lp, &Options::default());

    match sol.status {
        Status::Optimal => {
            println!("optimum   = {:.6}", sol.objective);
            println!("x         = {:?}", sol.x);      // length lp.num_cols()
            println!("iterations = {}", sol.iters);
        }
        Status::Infeasible => println!("infeasible"),
        Status::Unbounded => println!("unbounded"),
        Status::IterationLimit => println!("no answer within the resource caps"),
    }
    Ok(())
}
```

Two properties worth relying on:

- **`solve` returns no error type.** Every outcome is a `Status`. It does not panic on a well-formed
  model.
- **Results are in the original space and sense.** The solver minimises internally and converts
  back; presolve and scaling are undone before you see anything.

`sol.x` has length `lp.num_cols()` and is meaningful when the status is `Optimal`.

## Configuring the solve

`Options::default()` **is** the shipped configuration — the same one `einheit lp` runs with no
flags. Override from it rather than constructing an `Options` field by field:

```rust
use einheit_lp::simplex::{Options, PresolveMode};

let opts = Options {
    presolve: PresolveMode::Off,
    time_limit: Some(30.0),
    max_iters: 250_000,
    ..Options::default()   // ← not optional style; see below
};
```

:::danger[Always spread `..Options::default()`]
Without the tail you are constructing every unnamed field from scratch, and each strategy selector's
own `Default` is the *historical baseline* — the arm it was introduced against — not what ships.
An `Options` built without the spread silently reverts the driver to primal, the edge weight to
Dantzig, phase 1 to cost-shift, and presolve to the row-gated regime.

See [How configuration works](/einheit/config/).
:::

## Handling malformed input

Both readers return a `Result`, and the error carries a human-readable message plus, when known, the
1-based source line:

```rust
use einheit_lp::mps::parse_mps;

let bad = "NAME demo\nROWS\n X bad\nENDATA\n";
match parse_mps(bad) {
    Ok(lp) => println!("parsed {} columns", lp.num_cols()),
    Err(e) => eprintln!("{e}"),   // Display includes "(line 3)"
}
```

## Solving a MIP

```rust
use einheit_mip::{MipOptions, MipStatus, solve_mip};

let sol = solve_mip(&lp, &MipOptions::default());

if sol.status == MipStatus::Optimal {
    println!("proven optimum {} in {} nodes", sol.objective, sol.nodes);
} else {
    println!("{} — best {} , bound {}, gap {}",
             sol.status.as_str(), sol.objective, sol.dual_bound, sol.gap);
}
```

`MipOptions` wraps an LP `Options` in its `lp` field; the driver forces the dual driver and
presolve-off on it at entry. See [MIP options](/einheit/config/mip/).

## Where to go next

- [Entry points](/einheit/library/entry-points/) — `solve` is one of nine; the others let you swap a
  strategy or warm-start.
- [Building a model](/einheit/library/model/) — construct an `Lp` directly, without a file.
- [Reading a Solution](/einheit/library/solution/) — every field, including the diagnostics.
- [rustdoc](/einheit/api/einheit/index.html) — the full type-level reference.
