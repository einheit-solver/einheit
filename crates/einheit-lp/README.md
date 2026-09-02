# einheit-lp

Einheit's sparse LP solver: a primal and dual simplex over a sparse LU factorization, with
presolve, warm start, and steepest-edge pricing.

This is the engine, packaged on its own. Most people want
[`einheit`](https://crates.io/crates/einheit) instead — the umbrella crate re-exports everything
here as `einheit::lp` and adds the command-line tool. Depend on `einheit-lp` when you want the LP
solver and nothing else.

## Getting a model in

Three interchangeable paths, all producing the same `Lp`:

| | |
|---|---|
| `mps::parse_mps` | MPS files, the MIPLIB and Netlib format |
| `lp_format::parse_lp` | CPLEX / Gurobi LP format |
| `LpBuilder` | built in code, no file needed |

```rust
use einheit_lp::{LpBuilder, Sense, Status, simplex};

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

`simplex::Options` controls tolerances, the iteration cap, the driver (primal or dual), and
presolve. `simplex::solve_as` goes further: it names a strategy composition as a type, so a
pricing rule or ratio test of your own can take one of its seats without forking the crate.

## Documentation

<https://docs.einheit.tech> — the guides, the option reference, and the API docs.

## License

MIT. See [LICENSE](../../LICENSE) and [NOTICE](../../NOTICE).
