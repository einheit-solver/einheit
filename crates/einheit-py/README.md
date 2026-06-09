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
- `Lp` — `num_rows`, `num_cols`, `nnz`, `name` (read-only). A native model builder lands
  with the Rust builder (issue #12).
- `solve(lp, *, max_iters=None) -> Solution` — solve to optimum / infeasible / unbounded.
  Releases the GIL while the simplex runs.
- `Solution` — `status` (`"optimal"` | `"infeasible"` | `"unbounded"` | `"iteration_limit"`),
  `is_optimal`, `objective`, `x`, `iterations`.

## Build from source

Built with [maturin](https://www.maturin.rs) (needs a Rust toolchain):

```sh
cd crates/einheit-py
uv run maturin develop      # build + install into the uv env (editable)
uv run pytest               # run the tests
```

Or `just python-build` / `just python-test` from the repo root.
