---
title: What Einheit is
description: The LP engine, the interfaces, and what the solver can and cannot prove today.
sidebar:
  order: 1
---

Einheit is a linear-programming solver written in Rust. It solves an LP to a proven optimum, or
proves it infeasible or unbounded. Mixed-integer support is
[experimental and coming soon](/einheit/milp/).

## The engine

`einheit-lp` is a sparse **dual simplex** with steepest-edge pricing, bound-flipping phase 1, a
bound-flipping ratio test, a Markowitz threshold-pivoting sparse LU with Forrest–Tomlin-style
updates and hyper-sparse triangular solves, an aggressive presolve, and residual-gated
geometric-mean scaling. A [primal simplex](/einheit/lp/primal-simplex/) is available as a second
driver. See [The LP solver](/einheit/lp/) for the full pipeline.

## Three interfaces

| Interface | Entry point | Use it when |
| --- | --- | --- |
| **Command line** | `einheit`, `einheit lp` | You have a file and want an answer, or you are benchmarking. |
| **Rust library** | `einheit::lp` (the `einheit-lp` crate) | You are embedding the solver, building models in memory, or warm-starting. |
| **Python** | `import einheit` | You model in Python, PuLP, or Pyomo. |

## The shape of a problem

Everything reduces to one canonical form — two-sided **ranged rows** and **bounded columns**:

```text
optimize    cᵀx + c₀
subject to  row_lower ≤ A x ≤ row_upper
            col_lower ≤   x ≤ col_upper
```

`≤`, `≥`, `=`, ranged rows, free variables, fixed variables, and every MPS bound type collapse into
this shape, so nothing downstream needs a special case. `A` is stored column-major (CSC). The
objective is minimised or maximised per the model's `OBJSENSE`, and results are always reported back
in the model's **original** sense.

Integer and binary columns are read faithfully from the input; `einheit lp` solves the
**relaxation**, which is a well-defined solve of the same model.

## What it will and will not claim

The solver is deliberately conservative about its own status tokens:

- `Optimal` / `status=optimal` means a **proven** optimum. It is never returned for a
  "close enough" stop.
- Hitting an iteration or time cap reports that cap. It never degrades into a false
  `Optimal` or `Infeasible`.

## Where to go next

- [Install](/einheit/start/install/) — build the binary or the Python wheel.
- [Quick start](/einheit/start/quickstart/) — solve something in under a minute.
- [The LP solver](/einheit/lp/) — the pipeline every option plugs into.
- [How configuration works](/einheit/start/configuration/) — read this before touching any flag.
