# einheit

einheit is a linear-programming solver written in Rust. It solves an LP to a proven optimum, or
proves it infeasible or unbounded — a sparse dual simplex with steepest-edge pricing, an aggressive
presolve, a Markowitz-pivoting sparse LU with Forrest–Tomlin-style updates, and residual-gated
scaling. A primal simplex is available as a second driver.

Mixed-integer support (branch and bound over the LP engine) is experimental and not yet documented.
`einheit mip` exists; treat it as a work in progress.

## Status

Pre-1.0 (`0.3.0`). The workspace crates are not yet published to crates.io, and the Python bindings
are not yet on PyPI — everything installs from source or from a GitHub Release (below). The public
Rust API (`einheit_lp::{model, mps, lp_format, simplex, solution}`) is being held stable across
internal changes, but nothing here carries a semver guarantee yet.

On two published Netlib-family benchmark suites (Infeasible, Kennington), einheit's dual simplex
currently solves faster than the strongest open-source baseline we measured against — 1.27× and
1.81× respectively. That is an honest snapshot on two suites, not a claim of overall state of the
art, and it says nothing about the (nonexistent) MILP performance.

## Three ways in

| Interface | Entry point | Use it when |
| --- | --- | --- |
| **Command line** | `einheit`, `einheit lp` | You have an `.mps` or `.lp` file and want an answer. |
| **Rust library** | `einheit::lp` (the `einheit-lp` crate) | You are embedding the solver or building models in memory. |
| **Python** | `import einheit` | You model in Python, PuLP, or Pyomo. |

## Quick start

### Command line

```sh
git clone https://github.com/einheit-solver/einheit
cd einheit
cargo build --release -p einheit
./target/release/einheit lp crates/einheit-lp/tests/fixtures/afiro.mps
```

```console
Model status: Optimal
Objective value: -464.753142857143
Simplex iterations: 13
```

`einheit <file>` picks LP or MIP off the model's own integrality markers; `einheit lp <file>` forces
the LP engine and solves the relaxation of an integer model.

### Rust library

```toml
[dependencies]
einheit-lp = { path = "../einheit/crates/einheit-lp" }
```

```rust
use einheit_lp::{mps, simplex, Options};

let lp = mps::parse(&std::fs::read_to_string("model.mps")?)?;
let solution = simplex::solve(&lp, &Options::default());
```

### Python

Pre-built wheels (Linux x86_64, macOS arm64, Windows x86_64) attach to every
[GitHub Release](https://github.com/einheit-solver/einheit/releases):

```sh
pip install einheit \
  --find-links https://github.com/einheit-solver/einheit/releases/expanded_assets/<tag>
```

```python
import einheit

lp = einheit.parse_mps(open("afiro.mps").read())
sol = einheit.solve(lp)
print(sol.status, sol.objective)
```

PuLP and Pyomo backends ship in the same wheel: `pip install "einheit[pulp]"` /
`"einheit[pyomo]"`.

## Documentation

The full guide — configuration, the LP pipeline, input formats, the Rust and Python API reference,
and a complete option cheatsheet — is an [Astro Starlight](https://starlight.astro.build) site under
[`docs/`](docs/). See [docs/README.md](docs/README.md) to build it yourself.

It builds and renders correctly as-is, in a fallback sans-serif — the brand typeface (Satoshi) isn't
in this repo on purpose: it's licensed under ITF FFL 2.0, which permits self-hosting but forbids
redistributing the font file through a repository, so each user gets their own copy. Download it from
[fontshare.com/fonts/satoshi](https://www.fontshare.com/fonts/satoshi) and place it at
`docs/src/fonts/Satoshi-Variable.woff2` if you want it; see
[CONTRIBUTING.md](CONTRIBUTING.md#fonts) for the full explanation.

## Building & testing

```sh
just rust-build       # build the workspace
just rust-testing      # tests + doctests
just code-hygiene      # the full local pipeline: fmt, clippy, tests, gated-features, deny, py hygiene
```

[`just`](https://github.com/casey/just) lists every recipe (`just --list`); `just` alone is
equivalent. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow.

## License

MIT — see [LICENSE](LICENSE). einheit contains no third-party source code: each mechanism cites
the published algorithm it implements in the source, beside the code that implements it.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
