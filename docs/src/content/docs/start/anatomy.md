---
title: Anatomy of a solve
description: The pipeline an LP runs through, and which configuration group governs each stage.
sidebar:
  order: 4
---

Almost every option in the reference plugs into one specific stage of the pipeline below. Knowing
which stage a knob belongs to is usually enough to know whether it can possibly matter for your
model.

## The LP pipeline

```text
   read  ─►  presolve  ─►  scale  ─►  route  ─►  factorize  ─►  simplex loop  ─►  postsolve
   MPS/LP    reductions   geometric   method    sparse LU      pricing            back to
             + postsolve  mean, gated  choice   Markowitz      ratio test         original
             map                                               update             space
```

### 1. Read

An MPS or CPLEX LP file becomes an `Lp`: ranged rows, bounded columns, column-major `A`. Integrality
markers are recorded but not acted on by the LP engine.

→ [Input formats](/einheit/formats/mps/)

### 2. Presolve

Reductions shrink the model before the simplex sees it: empty and singleton rows, forcing and
dominated rows, fixed and implied-free columns, doubleton and aggregator equality substitutions,
bound propagation, and a parallel-row merge. Each reduction records how to undo itself, so the
solution is mapped back to the original space at the end.

Presolve is **on** by default and runs an aggressive configuration with a per-instance safety gate:
if the aggressive pass does not shrink the model enough, the result reverts to a conservative
doubleton-only reduction, so a model the aggressor does not help takes zero risk.

→ [Presolve configuration](/einheit/config/presolve/)

### 3. Scale

Iterated geometric-mean row/column scaling, applied to the presolved model. It is **on** by default
but *gated*: the scaler computes the factors, checks whether the result is actually
well-conditioned, and declines when it is not — leaving those solves byte-for-byte identical to an
unscaled run. Factors are powers of two, so scaling itself adds no round-off, and the solution is
unscaled on return.

→ [Scaling](/einheit/config/scaling/)

### 4. Route

An optional structural selector can look at the model's shape and route it to a different method —
today, sending network-like models to a primal simplex with a structural crash basis and everything
else to the dual carry. It is **off** by default.

→ [Start construction & routing](/einheit/config/routing/)

### 5. Factorize

The starting basis is factorized with a Markowitz threshold-pivoting sparse LU. During the solve the
factorization is *updated* per pivot rather than rebuilt, and a rebuild is triggered by whichever
comes first: a residual/drift signal, a synthetic work clock on accumulated eta fill, or a hard
count budget.

→ [Factorization](/einheit/config/factorization/)

### 6. The simplex loop

The default driver is the **dual** simplex. One iteration is:

1. **Phase 1** (cold start only) — reach dual feasibility. The default does it by solving a
   synthetic-bound subproblem at the true costs, so there is no cost shift to unwind afterwards.
2. **CHUZR** — choose the leaving row by dual steepest edge (infeasibility ÷ edge norm), with an
   optional degeneracy-compatibility filter breaking near-ties toward a productive step.
3. **Pivot row** — project the leaving row through the factorization (BTRAN).
4. **CHUZC / ratio test** — choose the entering column. The default takes the bound-flipping long
   step: extend through the breakpoints of boxed nonbasic variables, flipping each, instead of
   stopping at the first.
5. **FTRAN** — solve for the entering column.
6. **Update** — pivot, update the factorization, update the edge weights, check drift.

→ [Driver & pricing](/einheit/config/driver/) · [Dual simplex tuning](/einheit/config/dual/)

### 7. Postsolve

The reduced solution is mapped back through the presolve reductions and unscaled, so `x`, the
objective, and the reported status are always in the model's original space and sense.

## The MIP pipeline

Branch and bound wraps the LP engine. Each node is a **bound-delta** from its parent, and solving a
node is a dual warm-start on the shared root LP — never a model copy, never a fresh factorization.

```text
   root LP ─► [ optional feasibility pump / rounding dive ]
            ─► branch (most-fractional | pseudocost)
            ─► node LP (dual warm-start)
            ─► prune (never over-prune)  ─► repeat until proven or a budget stops it
```

Two v1 invariants the driver enforces on the caller's LP options rather than trusting them:

- The node driver is **always** the dual simplex (it is the warm-start driver).
- LP **presolve is off** for the whole search — the LP presolve's column substitution eliminates
  variables branch and bound must branch on, so it is not MIP-sound. Every incumbent is therefore
  verified against the un-reduced original model.

→ [MIP options](/einheit/config/mip/)

## Where each option group lives

| Stage | Configuration group |
| --- | --- |
| Resource caps, tolerances | [Limits & tolerances](/einheit/config/limits/) |
| Which simplex runs, entering rule | [Driver & pricing](/einheit/config/driver/) |
| Phase 1, edge weights, ratio test, positive edge | [Dual simplex tuning](/einheit/config/dual/) |
| LU kernel, updates, refactorize triggers, solve routing | [Factorization](/einheit/config/factorization/) |
| Reductions, fill discipline, the per-instance gate | [Presolve](/einheit/config/presolve/) |
| Geometric-mean scaling and its conditioning gate | [Scaling](/einheit/config/scaling/) |
| Crash basis, structural method selection | [Start construction & routing](/einheit/config/routing/) |
| Branch and bound, heuristics, gap | [MIP options](/einheit/config/mip/) |
| Instrumentation that compiles out | [Cargo features](/einheit/config/features/) |
