---
title: Python bindings
description: A PyO3 extension exposing the LP engine — native API, PuLP backend, Pyomo backend.
sidebar:
  order: 1
---

Einheit exposes its LP engine to Python through a thin [PyO3](https://pyo3.rs) extension module.
The solver runs as compiled Rust with the GIL released; Python just drives it.

Three ways in:

| Interface | Import | Use it when |
| --- | --- | --- |
| **Native API** | `import einheit` | You have an MPS/LP file, or you want to build a model with the fluent builder. |
| **PuLP backend** | `from einheit.pulp import EinheitSolver` | You already model in PuLP. |
| **Pyomo backend** | `import einheit.pyomo` | You already model in Pyomo. |

```python
import einheit

lp = einheit.parse_mps(open("afiro.mps").read())
sol = einheit.solve(lp)
print(sol.status, sol.objective)
```

## Scope

The bindings cover the **LP engine**. A model containing integer or binary variables, SOS
constraints, or quadratic terms is **rejected with a clear error** rather than silently relaxed —
if you want the relaxation, drop the integrality in your model and ask for it explicitly.

Branch and bound is not exposed to Python yet; use the [`einheit mip` CLI](/einheit/cli/mip/) or the
Rust `einheit_mip` crate.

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
CLI follows; see [How configuration works](/einheit/config/).

The remaining ~80 options are not yet plumbed through the bindings. Use the CLI or the Rust library
if you need one of them.

## Next

- [Install](/einheit/python/install/)
- [Native API](/einheit/python/native-api/)
- [PuLP backend](/einheit/python/pulp/)
- [Pyomo backend](/einheit/python/pyomo/)
