---
title: good_lp backend
description: Solve a good_lp model with einheit — the einheit-good-lp crate.
sidebar:
  order: 5
---

`einheit-good-lp` registers einheit as a solver for [good_lp](https://crates.io/crates/good_lp), a
Rust modelling library. You build the model with `good_lp`'s API and pass
`einheit_good_lp::einheit` to `.using(...)`; the solve runs in einheit.

## Install

```sh
cargo add einheit-good-lp
```

The `good_lp` integration is this crate's whole purpose and is on by default. If you want the crate
in a dependency tree without pulling `good_lp`'s and `lp-solvers`' transitive dependencies, turn it
off with `default-features = false` — which leaves the crate empty.

## Usage

```rust
use einheit_good_lp::einheit;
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
  relaxation. The PuLP and Pyomo backends reject integer variables instead, and the `einheit`
  command refuses an integer model unless you run `einheit lp`.
- **Default options.** The solve runs with [`Options::default()`](/start/configuration/) —
  there is no option surface yet.
- **Values are `f32`.** The `lp-solvers` solution type stores results as single-precision floats.

## References

- [good_lp on crates.io](https://crates.io/crates/good_lp) — the modelling API.
- [`einheit-good-lp` source](https://github.com/einheit-solver/einheit/tree/main/crates/einheit-good-lp).
