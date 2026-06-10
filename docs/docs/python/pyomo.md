# Pyomo backend

`einheit.pyomo` registers einheit as a Pyomo solver under the name `"einheit"` on
Pyomo's modern `SolverFactory`.  Import the module once to activate the registration.

## Quickstart

```python
import pyomo.environ as pyo
import einheit.pyomo  # registers the "einheit" solver

m = pyo.ConcreteModel()
m.x = pyo.Var(domain=pyo.NonNegativeReals)
m.y = pyo.Var(domain=pyo.NonNegativeReals)
m.obj = pyo.Objective(expr=3 * m.x + 2 * m.y, sense=pyo.maximize)
m.c1 = pyo.Constraint(expr=m.x + m.y <= 4)
m.c2 = pyo.Constraint(expr=m.x + 3 * m.y <= 6)

res = pyo.SolverFactory("einheit").solve(m)
print(pyo.value(m.x), pyo.value(m.y))  # 4.0  0.0
```

## How it works

`EinheitSolver` bridges Pyomo to einheit via MPS:

1. The Pyomo model is written to a temporary MPS file with `symbolic_solver_labels=True`,
   producing a symbol map that maps each MPS column label back to the `VarData` it came
   from (Pyomo mangles names, e.g. `x[1]` → `x(1)`, so the symbol map is the only
   reliable bridge).
2. einheit parses and solves the MPS file natively.
3. The primal solution `sol.x[j]` is loaded into the Pyomo model via
   `results.solution_loader`, keyed through the symbol map.

## Limitations

- **LP only** — a model with integer or binary variables is rejected with a `ValueError`.
  Relax integrality to solve the continuous relaxation with einheit.
- Duals and reduced costs are not yet surfaced (issue #23).

## API reference

::: einheit.pyomo.EinheitSolver
    options:
      show_source: false
      members:
        - available
        - version
        - solve
