---
title: What Einheit is
description: The LP engine, the MILP solver, the interfaces, and what the solver can and cannot prove today.
sidebar:
  order: 1
---

Einheit is a linear and mixed-integer programming solver written in Rust. It solves an LP to a proven optimum, or
proves it infeasible or unbounded. Its [MILP solver](/milp/), a preview, solves mixed-integer
programs by branch and bound on the same LP engine.

## The engine

Einheit solves linear programs with the **simplex method**. A linear program's best answer always
sits at a corner of the region of allowed answers, so the solver moves from corner to corner,
improving as it goes, until no move improves the objective. Arriving there is the proof: if nothing
adjacent is better, nothing anywhere is.

Most of the work is not choosing the next corner but the linear algebra behind each step, so that is
where the engine spends its effort:

- Real models are mostly zeros — a constraint typically involves a handful of the variables, not all
  of them. Einheit stores and works on only the entries that are there.
- Every step re-solves a system that barely changed since the last one, so the solver keeps that
  work factored and updates it, instead of redoing it from scratch.
- Before any of it, **presolve** removes what does not need solving — variables their bounds already
  pin down, constraints another constraint already implies — and **scaling** rebalances models whose
  numbers span many orders of magnitude, which is where accuracy is otherwise lost.

The default is the [dual simplex](/lp/dual-simplex/), which is usually the faster of the two on
models people actually have; the [primal simplex](/lp/primal-simplex/) is available as a second
driver. [The LP solver](/lp/) walks the full pipeline and names every technique.

## Three interfaces

| Interface | Entry point | Use it when |
| --- | --- | --- |
| **Command line** | `einheit`, `einheit lp`, `einheit mip` | You have a file and want an answer, or you are benchmarking. |
| **Rust library** | `einheit::solve`; the engines as `einheit::lp` (the `einheit-lp` crate) and `einheit::mip` (the `einheit-mip` crate) | You are embedding the solver, building models in memory, or warm-starting. |
| **Python** | `import einheit` | You model in Python, PuLP, or Pyomo. |

## The shape of a problem

Everything reduces to one canonical form — two-sided **ranged rows** and **bounded columns**:

$$
\begin{aligned}
\min_{x} \quad & c^{\mathsf{T}} x + c_0 \\[2pt]
\text{subject to} \quad & L \;\le\; A x \;\le\; U \\[2pt]
& \ell \;\le\; \phantom{A} x \;\le\; u
\end{aligned}
$$

$L$ and $U$ are `row_lower` and `row_upper`; $\ell$ and $u$ are `col_lower` and `col_upper`.

`≤`, `≥`, `=`, ranged rows, free variables, fixed variables, and every MPS bound type collapse into
this shape, so nothing downstream needs a special case. `A` is stored column-major (CSC). The
objective is minimised or maximised per the model's `OBJSENSE`, and results are always reported back
in the model's **original** sense.

Integer and binary columns are read faithfully from the input. `einheit` solves a model with
integer columns by [branch and bound](/milp/); `einheit lp` solves its **relaxation**, which is a
well-defined solve of the same model.

## What it will and will not claim

The solver is deliberately conservative about its own status tokens:

- `Optimal` / `status=optimal` means a **proven** optimum. It is never returned for a
  "close enough" stop.
- Hitting an iteration or time cap reports that cap. It never degrades into a false
  `Optimal` or `Infeasible`.
- A MIP solve stopped at a relative gap reports `gaplimit`, not `optimal`.

## Where to go next

- [Install for Rust](/install/rust/) — the command line and the crates.
- [Install for Python](/install/python/) — the wheel and the modelling-library extras.
- [Quick start](/start/quickstart/) — solve something in under a minute.
- [The LP solver](/lp/) — the pipeline every option plugs into.
- [How configuration works](/start/configuration/) — read this before touching any flag.
