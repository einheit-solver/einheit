# PuLP backend

`einheit.pulp.EinheitSolver` is a `pulp.LpSolver` subclass — use it exactly like any
other PuLP solver.

## Quickstart

```python
import pulp
from einheit.pulp import EinheitSolver

prob = pulp.LpProblem("demo", pulp.LpMaximize)
x = pulp.LpVariable("x", lowBound=0)
y = pulp.LpVariable("y", lowBound=0)
prob += 3 * x + 2 * y        # objective
prob += x + y <= 4            # constraint 1
prob += x + 3 * y <= 6       # constraint 2

prob.solve(EinheitSolver(msg=False))
print(pulp.value(x), pulp.value(y))  # 4.0  0.0
```

## How it works

`EinheitSolver` bridges PuLP to einheit via MPS:

1. The PuLP model is written to a temporary MPS file with an explicit `OBJSENSE`
   section (`with_objsense=True`) — this is necessary because PuLP's default writes
   the sense as a `*SENSE:` comment, which einheit's parser ignores; without it,
   maximize models are silently minimized.
2. einheit parses and solves the MPS file natively.
3. The primal solution `sol.x[j]` is mapped back onto each `LpVariable` by name via
   `Lp.col_names` (which mirror the MPS column labels PuLP wrote).

## Limitations

- **LP only** — a model with integer or binary variables is rejected with a
  `ValueError` rather than silently relaxed.  Drop the integrality (`cat='Continuous'`)
  to solve the continuous relaxation.
- Duals and reduced costs are not yet surfaced (issue #22).

## API reference

::: einheit.pulp.EinheitSolver
    options:
      show_source: false
      members:
        - available
        - actualSolve
