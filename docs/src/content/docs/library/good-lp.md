---
title: good_lp backend
description: Solve a good_lp model with einheit through the crate's good_lp feature.
sidebar:
  order: 5
---

The `good_lp` feature registers einheit as a solver for [good_lp](https://crates.io/crates/good_lp),
a Rust modelling library. You build the model with `good_lp`'s API and pass
`einheit::good_lp::einheit` to `.using(...)`. The solve runs in einheit.

## Install

```sh
cargo add einheit --features good_lp
cargo add good_lp
```

The feature is off by default, so a build without it does not compile `good_lp`, `lp-solvers` and
their dependencies.

## Usage

```rust
use einheit::good_lp::einheit;
use good_lp::{variables, variable, SolverModel, Solution};

variables! {
    vars:
        0 <= x <= 4;
        0 <= y <= 4;
}
let solution = vars
    .maximise(x + y)
    .using(einheit)
    .with((x + y) << 6.)
    .solve()
    .unwrap();

assert!((solution.value(x) + solution.value(y) - 6.).abs() < 1e-6);
```

The full `good_lp` modelling API works — variables, objective, constraints, equality, bounds.

## How it works

`good_lp` keeps its internal model fields `pub(crate)`, so an external crate cannot read them
directly. The bridge uses `good_lp`'s `lp-solvers` integration instead: the model is serialized to
LP-format text, which einheit's [LP-format reader](/formats/lp/) parses, and the solve runs
on the parsed model. This is the same text-bridge pattern the Python PuLP and Pyomo backends use
over MPS. Solutions are mapped back to `good_lp` variables by column name.

Statuses map as follows: `Optimal`, `Infeasible`, and `Unbounded` return as the matching `good_lp`
statuses; hitting the iteration cap returns an error rather than a partial answer.

## Limitations

- **LP only.** The backend relaxes integer variables without a warning: bounds are honored and
  integrality is dropped, so a model with integer variables returns the optimum of its continuous
  relaxation. To solve the integer model, use [`einheit::mip`](/library/mip/) or the `einheit`
  command, which solves an integer model by branch and bound.
- **Default options.** The solve runs with [`Options::default()`](/start/configuration/) —
  there is no option surface yet.
- **Values are `f32`.** The `lp-solvers` solution type stores results as single-precision floats.

## References

- [good_lp on crates.io](https://crates.io/crates/good_lp) — the modelling API.
- [`einheit::good_lp` source](https://github.com/einheit-solver/einheit/tree/main/crates/einheit/src/good_lp.rs).
