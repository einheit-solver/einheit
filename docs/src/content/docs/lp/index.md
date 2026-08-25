---
title: The LP solver
description: What einheit-lp is, the pipeline a solve runs through, and which configuration group governs each stage.
sidebar:
  order: 0
---

`einheit-lp` solves a linear program to a proven optimum, or proves it infeasible or unbounded. It
is the engine the CLI runs by default, the Rust library exposes, and the Python bindings drive.

## The problem shape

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

Integer and binary columns are read faithfully from the input. `einheit lp` solves the
**relaxation** — integrality is recorded but not enforced. See [MILP](/einheit/milp/) for the status
of integer optimization support.

## The pipeline

```text
   read  ─►  presolve  ─►  scale  ─►  factorize  ─►  simplex loop  ─►  postsolve
   MPS/LP    reductions   geometric   sparse LU      pricing            back to
             + postsolve  mean, gated Markowitz      ratio test         original
                          (see below)                update             space
```

### 1. Read

An MPS or CPLEX LP file becomes an `Lp`: ranged rows, bounded columns, column-major `A`.
Integrality markers are recorded but not acted on by the LP engine.

→ [Input formats](/einheit/formats/mps/)

### 2. Presolve

Reductions shrink the model before the simplex sees it: empty and singleton rows, forcing and
dominated rows, fixed and implied-free columns, doubleton and aggregator equality substitutions,
bound propagation, and a parallel-row merge. Each reduction records how to undo itself, so the
solution is mapped back to the original space at the end.

Presolve is **on** by default and runs an aggressive configuration with a per-instance safety gate:
if the aggressive pass does not shrink the model enough, the result reverts to a conservative
doubleton-only reduction.

→ [Presolve](/einheit/lp/presolve/)

### 3. Scale

Iterated geometric-mean row/column scaling, applied to the presolved model. It is **on** by default
but gated: the scaler computes the factors, checks whether the result is actually well-conditioned,
and declines when it is not — leaving those solves byte-for-byte identical to an unscaled run.
Factors are powers of two, so scaling adds no round-off, and the solution is unscaled on return.

→ [Scaling](/einheit/lp/scaling/)

### 4. Factorize

The starting basis is factorized with a Markowitz threshold-pivoting sparse LU. During the solve the
factorization is *updated* per pivot rather than rebuilt, and a rebuild is triggered by whichever
comes first: a drift signal, a synthetic work clock on accumulated eta fill, or a hard count budget.

→ [Factorization](/einheit/lp/factorization/)

### 5. The simplex loop

The default driver is the [dual simplex](/einheit/lp/dual-simplex/). A
[primal simplex](/einheit/lp/primal-simplex/) is available as a second driver. Both sit on the same
factorization and pivot machinery; only the per-iteration choice of leaving and entering variable
differs. An optional selector can route network-like models to the primal with a crash basis — off
by default ([Start bases & method routing](/einheit/lp/routing/)).

### 6. Postsolve

The reduced solution is mapped back through the presolve reductions and unscaled, so `x`, the
objective, and the reported status are always in the model's original space and sense.

## Status values

- `Optimal` means a proven optimum. It is never returned for a "close enough" stop.
- `Infeasible` / `Unbounded` are proofs. Under the dual driver an infeasibility conclusion carries a
  Farkas certificate you can check yourself.
- `IterationLimit` covers both resource caps (`max_iters`, `time_limit`). It reports that no answer
  was reached within the budget; it makes no claim about the model.

See [Limits & tolerances](/einheit/lp/limits/) for the caps and tolerances.

## Where each configuration group lives

| Stage | Page |
| --- | --- |
| Resource caps, tolerances | [Limits & tolerances](/einheit/lp/limits/) |
| Dual driver and its approaches | [Dual simplex](/einheit/lp/dual-simplex/) |
| Primal driver and its approaches | [Primal simplex](/einheit/lp/primal-simplex/) |
| LU kernel, updates, refactorize triggers, solve routing | [Factorization](/einheit/lp/factorization/) |
| Reductions, fill discipline, the per-instance gate | [Presolve](/einheit/lp/presolve/) |
| Geometric-mean scaling and its conditioning gate | [Scaling](/einheit/lp/scaling/) |
| Crash basis, structural method selection | [Start bases & method routing](/einheit/lp/routing/) |
| Per-instance decisions from model shape | [Adaptive routes](/einheit/lp/adaptive/) |
| Instrumentation that compiles out | [Cargo features](/einheit/reference/features/) |
