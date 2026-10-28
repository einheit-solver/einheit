# einheit-lp

The linear programming engine of [Einheit](https://crates.io/crates/einheit): a primal and dual
simplex over a sparse LU factorization, with presolve, warm start, and steepest-edge pricing.

This crate is the engine on its own. Its one dependency is
[`einheit-model`](https://crates.io/crates/einheit-model), which holds the model it solves and the
readers that produce one. The
[`einheit`](https://crates.io/crates/einheit) crate re-exports it as `einheit::lp` and adds the
command-line tool. Both paths name the same types: `einheit::lp::simplex::Options` and
`einheit_lp::simplex::Options` are one type. The documentation is written against `einheit::lp`.
Depend on `einheit-lp` directly when you want the solver library and nothing else in your
dependency tree.

## Install

```sh
cargo add einheit-lp
```

Requires Rust 1.96 or newer.

## Getting a model in

The model and its readers live in [`einheit-model`](https://crates.io/crates/einheit-model);
`einheit-lp` re-exports `Lp`, `Sense` and `VarType`. Three interchangeable paths, all producing the
same `Lp`:

| | |
|---|---|
| `mps::parse_mps` | MPS files, the MIPLIB and Netlib format |
| `lp_format::parse_lp` | CPLEX / Gurobi LP format |
| `LpBuilder` | built in code, no file needed |

```rust
use einheit_lp::{Sense, Status, simplex};
use einheit_model::LpBuilder;

let mut b = LpBuilder::new();
b.sense(Sense::Maximize);
let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);

let lp = b.build().unwrap();
let solution = simplex::solve(&lp, &Default::default());

assert_eq!(solution.status, Status::Optimal);
assert!((solution.objective - 12.0).abs() < 1e-6);
```

`simplex::Options` controls tolerances, the iteration cap, the driver (primal or dual), presolve,
and which component fills each of the simplex's seats.

## Links

- Documentation: <https://docs.einheit.tech> — installation, guides, the option reference, and the
  API reference
- Website: <https://einheit.tech>

## License

MIT. See [LICENSE](../../LICENSE).
