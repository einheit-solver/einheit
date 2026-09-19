# einheit-good-lp

Solve [`good_lp`](https://crates.io/crates/good_lp) models with Einheit, a linear programming
solver written in Rust.

`good_lp` is a modelling layer: you write a problem once and hand it to a solver backend. This
crate is Einheit's backend, for projects that already model with `good_lp`. To call Einheit
directly, use [`einheit`](https://crates.io/crates/einheit) for the library and the command line,
or [`einheit-lp`](https://crates.io/crates/einheit-lp) for the library alone.

## Install

```sh
cargo add einheit-good-lp
```

Requires Rust 1.96 or newer. The integration is on by default; there is no feature to enable.

## Usage

```rust
use einheit_good_lp::einheit;
use good_lp::{Solution, SolverModel, variables};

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

## Scope

**LP only.** The backend solves the continuous relaxation: integer variables are relaxed to their
bounds rather than branched on, which matches how the MPS and LP-format readers behave. If your
model has integrality constraints, this backend will not enforce them.

## How it works

`good_lp` keeps its problem representation private to its own crate, so a backend living outside
it cannot read an objective or a constraint directly. This one uses `good_lp`'s `lp-solvers`
adaptor: the model is serialized to LP-format text, captured here, parsed with Einheit's own
reader, and solved. The same text-bridge approach the Python bindings use for PuLP and Pyomo.

## Links

- Documentation: <https://docs.einheit.tech> — installation, guides, the option reference, and the
  API reference
- Website: <https://einheit.tech>

## License

MIT. See [LICENSE](../../LICENSE) and [NOTICE](../../NOTICE).
