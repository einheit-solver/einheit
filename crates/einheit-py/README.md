# einheit (Python)

Python bindings for [Einheit](https://github.com/Dniskk/einheit), a racing LP/MIP
solver. A thin [PyO3](https://pyo3.rs) wrapper over the Rust core — the solver runs
native; Python just drives it.

```python
import einheit

lp = einheit.parse_mps(open("afiro.mps").read())
sol = einheit.solve(lp)
if sol.is_optimal:
    print(sol.objective)   # -464.7531428571
    print(sol.x)           # primal solution, length lp.num_cols
```

## API

- `parse_mps(text: str) -> Lp` — parse an MPS model (raises `ValueError` on a bad model).
- `parse_lp(text: str) -> Lp` — parse a CPLEX / Gurobi LP-format model (raises `ValueError`
  on a bad model). Produces the same `Lp` as `parse_mps` — the two readers are interchangeable.
- `Lp` — `num_rows`, `num_cols`, `nnz`, `name`, `col_names`, `row_names` (all read-only).
- `solve(lp, *, max_iters=None) -> Solution` — solve to optimum / infeasible / unbounded.
  Releases the GIL while the simplex runs.
- `Solution` — `status` (`"optimal"` | `"infeasible"` | `"unbounded"` | `"iteration_limit"`),
  `is_optimal`, `objective`, `x`, `iterations`.

## Install from a GitHub Release

Pre-built wheels (Linux x86_64, macOS arm64, Windows x86_64) attach to every
[GitHub Release](https://github.com/Dniskk/einheit/releases). No Rust toolchain required —
the compiled core is bundled inside the wheel.

```sh
# Replace <tag> with the release tag, e.g. v0.1.0.
# A GitHub personal-access token (read:packages scope) is required for private repos.
pip install einheit \
  --find-links https://github.com/Dniskk/einheit/releases/expanded_assets/<tag>
```

## Build from source

Built with [maturin](https://www.maturin.rs) (needs a Rust toolchain):

```sh
cd crates/einheit-py
uv run maturin develop      # build + install into the uv env (editable)
uv run pytest               # run the tests
```

Or from the repo root:

```sh
just python-build   # editable install into the uv dev env
just python-test    # build + run pytest
just python-wheel   # build a release wheel into crates/einheit-py/target/wheels/
```
