---
title: Overview
description: Add the crate, parse a model, solve it with einheit::solve, and read the result.
sidebar:
  order: 1
---

Einheit is a Rust library with no required dependencies.

```sh
cargo add einheit
```

`einheit::solve` solves any model. A model without integer columns is solved by the simplex
(`einheit::lp`). A model with integer columns is solved by branch and bound (`einheit::mip`, a
preview). Each engine also has its own `solve`, for when you need that engine's options, variants
or result in full.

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
| `einheit::Lp` | A model in sparse column-major (CSC) form. `col_type` marks the integer columns. |
| `einheit::parse_mps` / `einheit::parse_lp` | Readers, also as `einheit::mps` and `einheit::lp_format`. Both produce the same `Lp`. |
| `einheit::solve` / `einheit::solve_with` | Solve an `Lp` by the simplex or by branch and bound, with the default options or under an `einheit::Options`. |
| `einheit::Solution` | A `Status`, the objective and the point, plus the engine's own solution. |

## Parse and solve

```rust
use einheit::mps::parse_mps;
use einheit::Status;

fn run(path: &str) -> std::io::Result<()> {
    let text = std::fs::read_to_string(path)?;
    let lp = parse_mps(&text).expect("valid MPS");

    let sol = einheit::solve(&lp);

    match sol.status() {
        Status::Optimal => {
            println!("optimum = {:.6}", sol.objective());
            println!("x       = {:?}", sol.x());      // length lp.num_cols()
        }
        Status::Infeasible => println!("infeasible"),
        Status::Unbounded => println!("unbounded"),
        other => println!("no answer: {}", other.as_str()),
    }
    Ok(())
}
```

Two properties to rely on:

- **`solve` returns no error type.** Every outcome is a `Status`. It does not panic on a well-formed
  model.
- **Results are in the original space and sense.** The solver minimises internally and converts
  back; presolve and scaling are undone before you see anything.

`sol.x()` has length `lp.num_cols()`. It is empty when there is no point.

### The engine's result

`Solution::lp()` returns the simplex's `einheit::lp::Solution` when the model was solved as an LP:
iterations, the basis, the Farkas ray. `Solution::mip()` returns branch and bound's
`einheit::mip::Solution` when the model has integer columns: nodes, the dual bound, the gap. The
other returns `None`. [Reading a Solution](/library/solution/) and
[MILP from Rust](/library/mip/#read-the-solution) describe their fields.

### Integer models

A model with integer columns is solved by branch and bound with the components the `einheit`
command runs by default. Set `Options::relax` to solve its continuous relaxation instead. A build
without the `mip` feature has no branch and bound, and `einheit::solve` returns
`Status::Unsupported` for such a model.

## Configuring the solve

`einheit::Options` holds the settings both engines share and a section for each engine:

| Field | What it sets |
| --- | --- |
| `time_limit: Option<f64>` | The wall-clock budget in seconds, for whichever engine runs. Replaces the section's own `time_limit` when set. |
| `relax: bool` | Solve a model with integer columns as an LP. |
| `lp: einheit::lp::Options` | The simplex's options. |
| `mip: einheit::mip::Options` | Branch and bound's options. See [Every option at a glance](/milp/options/). |

`einheit::lp::Options::default()` **is** the shipped configuration — the same one `einheit lp`
runs with no flags. Change the fields you need and leave the rest at their defaults:

```rust
use einheit::lp::simplex::PresolveMode;

let mut opts = einheit::Options {
    time_limit: Some(30.0),
    ..einheit::Options::default()
};
opts.lp.presolve = PresolveMode::Off;
opts.lp.max_iters = 250_000;
```

To call the simplex directly, pass the same section to `einheit::lp::solve`. Build it from its
default:

```rust
use einheit::lp::simplex::{Options, PresolveMode};

let opts = Options {
    presolve: PresolveMode::Off,
    time_limit: Some(30.0),
    max_iters: 250_000,
    ..Options::default()   // ← not optional style; see below
};
let sol = einheit::lp::solve(&lp, &opts);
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
use einheit::mps::parse_mps;

let bad = "NAME demo\nROWS\n X bad\nENDATA\n";
match parse_mps(bad) {
    Ok(lp) => println!("parsed {} columns", lp.num_cols()),
    Err(e) => eprintln!("{e}"),   // Display includes "(line 3)"
}
```

## Where to go next

- [Entry points](/library/entry-points/) — the simplex's own `einheit::lp::solve` and the entry
  points that swap a strategy or warm-start.
- [MILP from Rust](/library/mip/) — `einheit::mip::solve` and its variants, a preview.
- [Building a model](/library/model/) — construct an `Lp` directly, without a file.
- [Reading a Solution](/library/solution/) — every field, including the diagnostics.
- [Rust API reference](/api/rust/lp/) — the full type-level reference.

## Interface stability

The public surface — `einheit::{solve, Options, Solution, Status}`, the model and its readers, and
`einheit::lp::{simplex, solution}` — is stable as new
strategies land. They arrive as new selector variants and new `Options` fields, not as signature
changes, and `Options::default()` composes them, so an existing caller keeps tracking the shipped
configuration without changing any code.

The LP output contract — [the report](/cli/output/) and the `stats.*` and `fp.*` blocks — is pinned,
because external tooling parses it.
