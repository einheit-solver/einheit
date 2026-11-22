<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/einheit-dark.png">
  <img alt="einheit" src="assets/einheit-light.png" width="340">
</picture>

einheit is a linear-programming solver written in Rust. It solves an LP to a proven optimum, or
proves it infeasible or unbounded — a sparse dual simplex with steepest-edge pricing, an aggressive
presolve, a Markowitz-pivoting sparse LU with Forrest–Tomlin-style updates, and residual-gated
scaling. A primal simplex is available as a second driver, and an interior-point method with
crossover as a third (`--set lp.ipm.enabled=true`).

einheit also solves mixed-integer models, as a **preview**: a branch-and-bound search over the LP
engine that races its work across cores, with presolve, propagation, root cuts and primal
heuristics. Its interfaces and defaults may change between releases.

## Installation

```sh
cargo install einheit                    # the command-line solver
cargo add einheit                        # the Rust library, as einheit::lp and einheit::mip
pip install einheit                      # the Python bindings
```

The Rust crates need Rust 1.96 or newer. `cargo install` builds with Cargo's default release settings; the install guide shows how to build the settings einheit ships. The Python bindings need Python 3.11 or newer, and
`pip install "einheit[pulp]"` or `"einheit[pyomo]"` adds the PuLP or Pyomo backend. Wheels are
published for Linux x86_64, macOS arm64 and Windows x86_64; on other platforms, build from source
(below).

## Quick start

```sh
einheit model.mps          # solve an LP, or a MILP if the model has integer variables
einheit lp model.mps       # force the LP engine, which solves an integer model's relaxation
einheit mip model.mps      # force the MILP engine (preview)
einheit lp --help          # every option, grouped, with its default
```

The format is chosen by file extension: `.lp` is read as CPLEX LP format, anything else as MPS.

```rust
use einheit::parse_mps;
use einheit::lp::simplex::{Options, solve};

let lp = parse_mps(&std::fs::read_to_string("model.mps")?).expect("valid MPS");
let solution = solve(&lp, &Options::default());
```

```python
import einheit

lp = einheit.parse_mps(open("model.mps").read())
sol = einheit.solve(lp)
print(sol.status, sol.objective)
```

## Build from source

The repository pins its Rust toolchain in `rust-toolchain.toml`, so [rustup](https://rustup.rs)
fetches the right version on the first build.

### Command line and Rust library

```sh
git clone https://github.com/einheit-solver/einheit
cd einheit
cargo build --profile dist -p einheit
./target/dist/einheit lp crates/einheit/tests/fixtures/afiro.mps
```

`dist` is the profile einheit ships (fat link-time optimization, one codegen unit), and its binary is
`target/dist/einheit`. `--release` builds faster and runs slower; use it while you develop. To depend on a checkout from another project, use a
path dependency:

```toml
[dependencies]
einheit = { path = "../einheit/crates/einheit" }
```

### Python bindings

The bindings build with [maturin](https://www.maturin.rs), driven by [uv](https://docs.astral.sh/uv/):

```sh
cd crates/einheit-py
uv run maturin develop      # compile and install into the uv environment (editable)
uv run pytest               # run the binding tests
```

From the repository root, the `just` recipes wrap the same steps:

```sh
just python-build   # editable install into the uv dev env
just python-test    # build + run pytest
just python-wheel   # release wheel into crates/einheit-py/target/wheels/
```

## Links

- [einheit.tech](https://einheit.tech) — the project site, and how einheit measures against the field
- [docs.einheit.tech](https://docs.einheit.tech) — the guide, input formats, configuration, and the
  Rust and Python API reference
- [Release notes](https://docs.einheit.tech/reference/release-notes/) — what changed in each release

## Contributing

Issues and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) has the full workflow —
building the workspace, running the tests, and the local hygiene pipeline (`just code-hygiene`) that
mirrors CI, so a green run locally is a green run here. The brand typeface is not in this repo and
the docs build without it; that file is licensed so that each user fetches their own copy, and
CONTRIBUTING.md explains how.

## License

MIT — see [LICENSE](LICENSE). einheit contains no third-party source code: each mechanism cites
the published algorithm it implements in the source, beside the code that implements it.
