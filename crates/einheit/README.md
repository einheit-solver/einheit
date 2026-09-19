# einheit

A racing MIP solver. This is the **umbrella crate**: it re-exports the solver engines under one
root and ships the `einheit` command-line tool.

Most people want this crate. If you only need the LP engine and nothing else, depend on
[`einheit-lp`](https://crates.io/crates/einheit-lp) directly.

## The command line

```sh
cargo install einheit
einheit model.mps                               # solve a linear program
einheit lp model.mps --stats                    # force the LP engine, with a statistics block
einheit lp model.mps --solution-file model.sol  # write the solution (.sol, or JSON for .json)
einheit lp --help                               # every option, grouped, with its default
```

`einheit` reads MPS and CPLEX LP format, chosen by file extension. A model with integer variables
is reported rather than solved: its continuous relaxation has a different optimum, and returning
that silently would look like an answer. Branch and bound is not part of a release yet.

The command-line tool is the crate's default `cli` feature. A library user can depend on
`einheit` with `default-features = false` to leave out the tool and its argument parser.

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

## Documentation

<https://docs.einheit.tech> — the guides, the option reference, and the API docs.

## License

MIT. See [LICENSE](../../LICENSE) and [NOTICE](../../NOTICE).
