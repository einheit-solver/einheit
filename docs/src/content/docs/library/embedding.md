---
title: Overview
description: Add the crate, parse a model, solve it, and read the result.
sidebar:
  order: 1
---

The LP engine is a plain Rust library with no required dependencies.

```sh
cargo add einheit
```

The solver is `einheit::lp`, which is what every example on this site uses.

:::note[If you see `einheit_lp::` instead]
`einheit::lp` is a re-export of the `einheit-lp` crate, so the two are the same code under two
paths: `einheit::lp::simplex::Options` and `einheit_lp::simplex::Options` are one type, and a
crate that depends on both does not get two of anything.

Depend on `einheit-lp` directly only to avoid pulling the command line with it. You will not
usually want to — the umbrella is the supported entry point, and it is where the documentation and
the [API reference](/api/rust/lp/) are written.

The solver's own output keeps the direct path: `stats.composition` prints Rust type names, so it
reads `einheit_lp::pricing::Devex` however you imported it.
:::

[Installation → Rust](/install/rust/) covers the rest, including building from a local checkout.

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
use einheit::lp::mps::parse_mps;
use einheit::lp::simplex::{Options, solve};
use einheit::lp::solution::Status;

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

Two properties to rely on:

- **`solve` returns no error type.** Every outcome is a `Status`. It does not panic on a well-formed
  model.
- **Results are in the original space and sense.** The solver minimises internally and converts
  back; presolve and scaling are undone before you see anything.

`sol.x` has length `lp.num_cols()` and is meaningful when the status is `Optimal`.

## Configuring the solve

`Options::default()` **is** the shipped configuration — the same one `einheit lp` runs with no
flags. Override from it rather than constructing an `Options` field by field:

```rust
use einheit::lp::simplex::{Options, PresolveMode};

let opts = Options {
    presolve: PresolveMode::Off,
    time_limit: Some(30.0),
    max_iters: 250_000,
    ..Options::default()   // ← not optional style; see below
};
```

:::danger[Always spread `..Options::default()`]
`Options` has around a hundred fields and the shipped configuration lives in its `Default`. Without
the tail the struct does not compile, and naming every field by hand to get around that pins a
configuration that will not follow the next release: a field added later takes your literal's
absence rather than the new default, and a field whose default flips keeps the old value silently.

Spread the tail and name only what you are changing. `Driver`, `EdgeWeightMode`, `DualPhase1Mode`
and `PresolveMode` have no `Default` of their own at all, so there is no per-selector fallback to
land on either way.

See [How configuration works](/start/configuration/).
:::

## Handling malformed input

Both readers return a `Result`, and the error carries a human-readable message plus, when known, the
1-based source line:

```rust
use einheit::lp::mps::parse_mps;

let bad = "NAME demo\nROWS\n X bad\nENDATA\n";
match parse_mps(bad) {
    Ok(lp) => println!("parsed {} columns", lp.num_cols()),
    Err(e) => eprintln!("{e}"),   // Display includes "(line 3)"
}
```

## Integer models

`solve` reads integrality markers but does not enforce them: on a model carrying them it solves the
**relaxation**, and the objective it returns is the relaxation's, not the integer optimum.

## Where to go next

- [Entry points](/library/entry-points/) — `solve` is one of nine; the others let you swap a
  strategy or warm-start.
- [Building a model](/library/model/) — construct an `Lp` directly, without a file.
- [Reading a Solution](/library/solution/) — every field, including the diagnostics.
- [Rust API reference](/api/rust/lp/) — the full type-level reference.

## Interface stability

The public surface — `einheit::lp::{model, mps, lp_format, simplex, solution}` — is stable as new
strategies land. They arrive as new selector variants and new `Options` fields, not as signature
changes, and `Options::default()` composes them, so an existing caller keeps tracking the shipped
configuration without changing any code.

The LP output contract — [the report](/cli/output/) and the `stats.*` and `fp.*` blocks — is pinned,
because external tooling parses it.
