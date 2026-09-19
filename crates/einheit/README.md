# einheit

Einheit is a linear programming solver written in Rust. It solves LPs with a primal and a dual
simplex method over a sparse LU factorization, with presolve and steepest-edge pricing.
Mixed-integer programming is in development: a branch-and-bound search that races its work across
cores. It is not part of a release yet.

This is the umbrella crate and the supported entry point to Einheit. It ships the `einheit`
command-line tool and re-exports the LP engine as `einheit::lp`, the path the documentation and
the API reference are written against. The engine is also published on its own as
[`einheit-lp`](https://crates.io/crates/einheit-lp).

## Install

Install the command-line tool:

```sh
cargo install einheit
```

Add the library to a project:

```sh
cargo add einheit
```

Both need Rust 1.96 or newer. The command-line tool is the default `cli` feature, so a project
that uses only the library can leave it and its argument parser out:

```sh
cargo add einheit --no-default-features
```

For Python, install the [`einheit`](https://pypi.org/project/einheit/) package from PyPI.

## The command line

```sh
einheit model.mps                               # solve a linear program
einheit lp model.mps --stats                    # force the LP engine, with a statistics block
einheit lp model.mps --solution-file model.sol  # write the solution (.sol, or JSON for .json)
einheit lp --help                               # every option, grouped, with its default
```

`einheit` reads MPS and CPLEX LP format, chosen by file extension. A model with integer variables
is reported rather than solved: its continuous relaxation has a different optimum, and returning
that silently would look like an answer.

## As a library

```rust
use einheit::lp::{LpBuilder, Sense, Status, simplex};

// maximize 3x + 2y  subject to  x + y <= 4,  x + 3y <= 6,  x, y >= 0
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

Always match on `status` before reading `objective` or `x` — they carry no meaning on a
non-optimal outcome.

## Links

- Documentation: <https://docs.einheit.tech> — installation, guides, the option reference, and the
  API reference
- Website: <https://einheit.tech>

## License

MIT. See [LICENSE](../../LICENSE) and [NOTICE](../../NOTICE).
