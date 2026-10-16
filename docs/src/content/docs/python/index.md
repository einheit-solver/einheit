---
title: Python bindings
description: A PyO3 extension exposing the LP engine and the MILP solver — native API, PuLP backend, Pyomo backend.
sidebar:
  order: 1
---

Einheit exposes its LP engine and its MILP solver to Python through a thin
[PyO3](https://pyo3.rs) extension module.
The solver runs as compiled Rust with the GIL released; Python drives it.

Four ways in:

| Interface | Import | Use it when |
| --- | --- | --- |
| **Native API** | `import einheit` | You have an MPS/LP file, or you want to build a model with the fluent builder. |
| **PuLP backend** | `from einheit.pulp import EinheitSolver` | You already model in PuLP. |
| **Pyomo backend** | `import einheit.pyomo` | You already model in Pyomo. |
| **einheit.form** (preview) | `import einheit.form` | You write the model once and bind it to many data sets. See [Model with einheit.form](/guides/modeling/einheit-form/). |

```python
import einheit

lp = einheit.parse_mps(open("afiro.mps").read())
sol = einheit.solve(lp)
print(sol.status, sol.objective)
```

## Scope

The bindings cover the LP engine and the MILP solver.

**`einheit.solve` solves a model with integer columns as a MIP.** Integer and binary columns are
read from the model, and `solve` runs the [MILP solver](/python/mip/), a preview, on a model that
has them. `solve(lp, relax=True)` solves the continuous relaxation instead, exactly as
`einheit lp` does.

**The PuLP and Pyomo backends** solve integer and binary variables with the MILP solver as well.

SOS sets and quadratic objective sections are not read at all: the MPS reader fails on an
unrecognised section header, so such a file is refused when it is parsed.

Dual variables and reduced costs are not surfaced by the bindings yet.

## Solver options from Python

`einheit.solve` takes keyword arguments, all defaulting to `None`:

```python
sol = einheit.solve(
    lp,
    max_iters=100_000,   # int  | None
    driver="dual",       # "primal" | "dual" | None
    presolve=True,       # bool | None
    edge_weight="steepest",  # "dantzig" | "steepest" | None
)
```

`None` **defers to the Rust `Options::default()`** — no Python-side value is hardcoded, so the
Python surface tracks a future Rust default change automatically. That is the same discipline the
CLI follows; see [How configuration works](/start/configuration/).

The remaining ~80 options are not yet plumbed through the bindings. Use the CLI or the Rust library
if you need one of them.

## Next

- [Install](/install/python/)
- [Native API](/python/native-api/)
- [PuLP backend](/python/pulp/)
- [Pyomo backend](/python/pyomo/)
- [Model with einheit.form](/guides/modeling/einheit-form/)
