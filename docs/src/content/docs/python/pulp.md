---
title: PuLP backend
description: EinheitSolver — a drop-in pulp.LpSolver subclass.
sidebar:
  order: 4
---

`einheit.pulp.EinheitSolver` is a `pulp.LpSolver` subclass. Use it exactly like any other PuLP
solver.

## Quick start

```python
import pulp
from einheit.pulp import EinheitSolver

prob = pulp.LpProblem("demo", pulp.LpMaximize)
x = pulp.LpVariable("x", lowBound=0)
y = pulp.LpVariable("y", lowBound=0)
prob += 3 * x + 2 * y      # objective
prob += x + y <= 4         # constraint 1
prob += x + 3 * y <= 6     # constraint 2

prob.solve(EinheitSolver(msg=False))
print(pulp.value(x), pulp.value(y))   # 4.0  0.0
```

Install the extra to get PuLP alongside the bindings:

```sh
pip install "einheit[pulp]"
```

## How it works

The bridge goes through MPS:

1. The PuLP model is written to a temporary MPS file **with an explicit `OBJSENSE` section**
   (`with_objsense=True`).
2. Einheit parses and solves that file natively.
3. The primal solution `sol.x[j]` is mapped back onto each `LpVariable` by name, via `Lp.col_names`
   — which mirror the MPS column labels PuLP wrote.

:::caution[Why `with_objsense=True` is load-bearing]
PuLP's default MPS writer records the sense as a `*SENSE:` **comment**, which Einheit's parser
ignores — so without the explicit `OBJSENSE` section a maximization model would be silently
*minimized*. The backend always passes it.
:::

## Limitations

- **LP only.** A model with integer or binary variables raises `ValueError` rather than being
  silently relaxed. Set `cat='Continuous'` if you want the relaxation.
- **No duals or reduced costs** — they are not surfaced by the bindings yet.

## API

```python
class EinheitSolver(pulp.LpSolver):
    def available(self) -> bool: ...
    def actualSolve(self, lp) -> int: ...
```

`available()` reports whether the compiled extension imported successfully; `actualSolve` is the
PuLP hook that runs the solve and loads the values back.
