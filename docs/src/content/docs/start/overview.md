---
title: What Einheit is
description: The two engines, the three interfaces, and what the solver can and cannot prove today.
sidebar:
  order: 1
---

Einheit is a mixed-integer programming solver built around one idea: **race, don't wait**. Where a
conventional solver walks the search tree one careful step at a time, Einheit is designed to set
branches running against each other and feed the first result back into the race.

Today that ambition is realised in two pieces, and this documentation is scrupulous about which is
which.

## Two engines

### `einheit-lp` — the LP engine

A sparse **dual simplex** with steepest-edge pricing, bound-flipping phase 1, a bound-flipping ratio
test, a Markowitz threshold-pivoting sparse LU with Forrest–Tomlin-style updates and hyper-sparse
triangular solves, an aggressive presolve, and residual-gated geometric-mean scaling. It solves a
linear program to a proven optimum, or proves it infeasible or unbounded (with a Farkas certificate
under the dual driver).

This is the mature half. It is what the CLI runs by default, what the Rust library exposes, and what
the Python bindings drive.

### `einheit-mip` — the branch-and-bound core

A **single-racer** branch and bound: one worker, no concurrency fabric yet. A node is a bound-delta
from its parent (never a model copy) and solving one is a dual warm-start on the shared root LP.
Most-fractional branching by default with a pseudocost brancher available, best-bound plus local
plunge node selection, an optional feasibility pump and rounding dive, and a never-over-prune
invariant.

No cuts, no conflict analysis, and no racing fabric — each is a later, measurement-pulled
ingredient. See [Limitations & roadmap](/einheit/reference/limitations/).

## Three interfaces

| Interface | Entry point | Use it when |
| --- | --- | --- |
| **Command line** | `einheit`, `einheit lp`, `einheit mip` | You have a file and want an answer, or you are benchmarking. |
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

Integer and binary columns are read faithfully from the input. `einheit mip` branches on them;
`einheit lp` solves the **relaxation**, which is a legitimate thing to ask for, not an accident.

## What it will and will not claim

The solver is deliberately conservative about its own status tokens:

- `Optimal` / `status=optimal` means a **proven** optimum. It is never returned for a
  "close enough" stop.
- A gap-limit stop reports `status=gaplimit` with the honest residual gap — not `optimal`, even
  though most of the field reports its own gap-limit stops that way.
- Hitting an iteration, node, or time cap reports that cap. It never degrades into a false
  `Optimal` or `Infeasible`.

## Where to go next

- [Install](/einheit/start/install/) — build the binary or the Python wheel.
- [Quick start](/einheit/start/quickstart/) — solve something in under a minute.
- [Anatomy of a solve](/einheit/start/anatomy/) — the pipeline every option plugs into.
- [How configuration works](/einheit/config/) — read this before touching any flag.
