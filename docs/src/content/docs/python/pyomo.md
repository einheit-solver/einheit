---
title: Pyomo backend
description: Einheit registered as a Pyomo solver on the modern SolverFactory.
sidebar:
  order: 5
---

`einheit.pyomo` registers Einheit as a Pyomo solver under the name `"einheit"` on Pyomo's modern
`SolverFactory`. Import the module once to activate the registration.

## Quick start

```python
import pyomo.environ as pyo
import einheit.pyomo   # registers the "einheit" solver

m = pyo.ConcreteModel()
m.x = pyo.Var(domain=pyo.NonNegativeReals)
m.y = pyo.Var(domain=pyo.NonNegativeReals)
m.obj = pyo.Objective(expr=3 * m.x + 2 * m.y, sense=pyo.maximize)
m.c1 = pyo.Constraint(expr=m.x + m.y <= 4)
m.c2 = pyo.Constraint(expr=m.x + 3 * m.y <= 6)

res = pyo.SolverFactory("einheit").solve(m)
print(pyo.value(m.x), pyo.value(m.y))   # 4.0  0.0
```

Install the extra to get Pyomo alongside the bindings:

```sh
pip install "einheit[pyomo]"
```

## How it works

1. The Pyomo model is written to a temporary MPS file with `symbolic_solver_labels=True`, producing
   a **symbol map** from each MPS column label back to the `VarData` it came from.
2. Einheit parses and solves that file natively.
3. The primal solution `sol.x[j]` is loaded into the model through `results.solution_loader`, keyed
   via the symbol map.

:::note[Why the symbol map, not the names]
Pyomo mangles indexed names when writing MPS — `x[1]` becomes `x(1)` — so matching on the label text
is unreliable. The symbol map is the only dependable bridge back to the original `VarData`.
:::

## Limitations

- **LP only.** A model with integer or binary variables raises `ValueError`. Relax the integrality
  to solve the continuous relaxation.
- **No duals or reduced costs** yet.

## API

```python
class EinheitSolver:
    def available(self) -> bool: ...
    def version(self) -> tuple: ...
    def solve(self, model, **kwargs): ...
```
