---
title: Limitations & roadmap
description: What lp einheit does today (LP relaxation, primal simplex, sparse LU, Devex) versus what is planned (hyper-sparsity, Forrest–Tomlin, presolve, dual driver, warm-start).
---

lp einheit is early and deliberately honest about what it does today versus what is planned. This
page is the current picture; it tracks the shipped code, not aspirations.

## What works today

- **Problem model** — linear programs in the two-sided ranged-row / bounded-column form, stored
  column-major (CSC).
- **MPS parser** — the [subset](../input-format/) MIPLIB and Netlib ship in, including `OBJSENSE`
  `MAXIMIZE` / `MINIMIZE`, ranged rows, and the common bound types.
- **Primal simplex** — a two-phase, bounded-variable **primal** simplex with **Devex** pricing that
  solves a model to a proven optimum, or proves it infeasible or unbounded. Validated against known
  optima (e.g. Netlib `afiro` = `-464.7531428571`).
- **Sparse LU factorization** — the basis is factored with a **Markowitz threshold-pivoting sparse
  LU** (sparse `L`/`U`, an eta-file per-pivot update, **residual-triggered refactorize**), so
  per-pivot work no longer scales with the dense `O(m²)`. (The earlier dense `B⁻¹` is kept as a
  reference implementation behind the same swappable interface.)
- **Both interfaces** — a [CLI](../install-and-cli/) and a [Rust library](../library-api/).

## Performance today (be realistic)

lp einheit is **correct, and now much faster on large LPs, but not yet at parity** with a production
solver. On tiny LPs it is competitive — even a touch faster than [HiGHS](https://highs.dev/) —
because at that size wall-clock time is dominated by process startup. On the classic mid-size Netlib
hard tier (hundreds-to-thousands of rows), milestone 3 closed the gap to HiGHS by roughly an order of
magnitude: from **~291× slower (the dense v1 baseline) to ~27×** (shifted geometric mean over the
tier). Those instances now solve in **~2.6–15 s** (e.g. `25fv47` 2.6 s, `80bau3b` 5.1 s,
`greenbea` 15 s), and **`greenbea`, which previously timed out, now solves**.

Three changes drove that: the **sparse LU** factorization (removing the dense `O(m²)`-per-pivot
wall), **Devex pricing** (fewer iterations than Dantzig), and a **residual-triggered refactorize**
(numerical robustness on the hardest instance).

The remaining ~27× gap, and the path to the **factor-2 target**, is the next milestone:

- **Hyper-sparse triangular solves** and **Forrest–Tomlin LU updates** — the per-pivot constant
  factor.
- **Presolve** — shrink the problem before the simplex sees it.
- Larger instances (e.g. the Mittelmann `brazil3`, ~14 k rows) still exceed a generous time limit and
  are the frontier these levers must reach.

So: trust the **answers** today, large LPs are now far more tractable than the early baseline — but
for performance-critical work an established solver is still faster until the milestone-4 levers land.

## Current limitations

- **LP relaxation only.** Integer variables are parsed but their integrality is **dropped** — an
  integer column is solved as a bounded continuous one. There is no branch-and-bound here; that lives
  in the surrounding Einheit MIP solver.
- **Primal driver only.** There is no dual simplex yet, and **no warm-start** — every solve starts
  cold from the all-slack basis. (Warm-starting from a parent basis after a few bound changes is the
  hot path for branch-and-bound and is the next major milestone.)
- **Simple factorization updates, no hyper-sparsity.** The basis uses a sparse LU, but the per-pivot
  **update** is a basic eta file (product form), and FTRAN/BTRAN are dense-in / dense-out.
  Forrest–Tomlin updates and **hyper-sparse** triangular solves — a major win on sparse LPs — are not
  yet implemented.
- **Ratio test is single-breakpoint.** Pricing is now **Devex** (Dantzig remains as a baseline), but
  the ratio test is still the standard single-breakpoint test plus an entering-variable bound flip; a
  long-step (bound-flipping) ratio test is not yet implemented.
- **No presolve or scaling.** The model is solved as given — there is no presolve tightening and no
  automatic scaling yet, so numerically awkward models may need care.
- **MPS input only.** The CPLEX LP format is not yet read.

## Roadmap

These are planned upgrades. The solver is built so each slots in behind a stable interface — pricing,
the factorization-update scheme, and the primal-vs-dual driver are all swappable, so adding them does
not change the public API you see in the [Library API](../library-api/).

**Milestone 4 — closing the remaining ~27× to the factor-2 target:**

- **Hyper-sparse FTRAN/BTRAN** and **Forrest–Tomlin** LU updates — cut the per-pivot constant
  factor, building on the sparse LU that already ships.
- **Presolve and scaling** — shrink and condition the model before the simplex sees it.

**Beyond milestone 4:**

- **Dual simplex driver** — the primary node solver for branch-and-bound.
- **Warm-start** — restore a basis and re-solve after a few bound changes in a handful of pivots.
- A **bound-flipping (long-step) ratio test** and **steepest-edge** pricing.
- **CPLEX LP format** input, alongside MPS.

:::note
The public API (`einheit::lp::{model, mps, simplex, solution}`) is stable across these changes; this
site and the API reference are updated as each milestone lands.
:::
