# Native Python API

The `einheit` package exposes the LP solver directly — no modeling layer, no extra
dependencies.  Parse an MPS model, solve it, read the result.

## Quickstart

```python
import einheit

# Parse an MPS file (raises ValueError on a malformed model).
lp = einheit.parse_mps(open("afiro.mps").read())

print(f"rows={lp.num_rows}, cols={lp.num_cols}, nnz={lp.nnz}")

# Solve — releases the GIL while the simplex runs.
sol = einheit.solve(lp)

if sol.is_optimal:
    print("objective:", sol.objective)   # e.g. -464.7531428571 for afiro
    print("iterations:", sol.iterations)
    # sol.x is aligned with lp.col_names
    for name, val in zip(lp.col_names, sol.x):
        if abs(val) > 1e-9:
            print(f"  {name} = {val}")
else:
    print("status:", sol.status)  # "infeasible" | "unbounded" | "iteration_limit"
```

## Iteration limit

Pass `max_iters` to cap the simplex:

```python
sol = einheit.solve(lp, max_iters=1000)
if sol.status == "iteration_limit":
    print("hit the cap after", sol.iterations, "iterations")
```

## API reference

::: einheit
    options:
      members:
        - parse_mps
        - solve
      show_source: false

::: einheit.Lp
    options:
      show_source: false

::: einheit.Solution
    options:
      show_source: false
