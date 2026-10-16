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

from pyomo.contrib.solver.common.factory import SolverFactory

res = SolverFactory("einheit").solve(m)
print(pyo.value(m.x), pyo.value(m.y))   # 4.0  0.0
```

The import is Pyomo's **modern** solver factory. The backend registers there and not on the legacy
`pyo.SolverFactory`, so `pyo.SolverFactory("einheit")` does not find it.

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

- **Integer variables** are solved by the [MILP solver](/python/mip/#pulp-and-pyomo), a preview.
  `solve(m, relax=True)` solves the continuous relaxation instead, and `time_limit`, `rel_gap`,
  `node_limit` and `threads` reach the search.
- **No duals or reduced costs** yet.

## API

```python
class EinheitSolver(SolverBase):
    def available(self) -> Availability: ...   # always Availability.FullLicense
    def version(self) -> tuple[int, ...]: ...
    def solve(self, model, **kwargs): ...
```
