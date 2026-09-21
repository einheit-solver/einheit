---
title: Python bindings
description: A PyO3 extension exposing the LP engine — native API, PuLP backend, Pyomo backend.
sidebar:
  order: 1
---

Einheit exposes its LP engine to Python through a thin [PyO3](https://pyo3.rs) extension module.
The solver runs as compiled Rust with the GIL released; Python drives it.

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

The bindings cover the **LP engine**, and the two halves treat integrality differently.

**`einheit.solve` solves the relaxation.** Integer and binary columns are read faithfully and
recorded on the model, and the native API then solves the continuous relaxation, exactly as
`einheit lp` does. It does not reject the model and it does not warn. If you hand it a
mixed-integer model, what comes back is an optimum of the relaxation, which is a bound on the
integer optimum and not an integer solution.

**The PuLP and Pyomo backends reject integrality** with a `ValueError` naming the offending
variable, because a modelling layer's user is asking for an answer to the model they wrote.

SOS sets and quadratic objective sections are not read at all: the MPS reader fails on an
unrecognised section header, so such a file is refused when it is parsed.

Mixed-integer optimization is experimental and coming soon; the bindings will expose it when it
ships. See [MILP support](/milp/).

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
