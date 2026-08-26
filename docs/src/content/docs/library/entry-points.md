---
title: Entry points
description: The nine ways into the solver — from the one-liner to full strategy control and dual warm-start.
sidebar:
  order: 2
---

`solve` runs the shipped composition. The other entry points exist because every strategy is a
swappable seam, and a caller sometimes needs to name the composition rather than accept the
default.

## The map

| Entry point | Honours `presolve`? | Scales? | You choose |
| --- | --- | --- | --- |
| `solve` | **yes** | **yes** | nothing — the shipped composition |
| `solve_with_approach` | yes | yes | a named structural approach |
| `solve_with` | no | no | the basis |
| `solve_with_pricing` | no | no | basis + pricer |
| `solve_with_ratio_test` | no | no | basis + pricer + ratio test |
| `solve_with_scaler` | no | **yes** | the scaler |
| `solve_scaled` | no | **yes** | the scaler + an inner solve closure |
| `solve_with_presolve` | explicit flag | no | an inner solve closure |
| `reoptimize` | no | no | a warm start (dual only) |

:::caution[Only `solve` reads `Options::presolve` and `Options::scale`]
The `solve_with*` strategy entries run the model they are handed, raw. If you compose your own
pipeline you own the presolve and scaling choke points — which is exactly what the CLI does. Both
fields are ignored on those paths. `solve` scales the *presolved* model through `solve_scaled` with
the residual-gated `GeometricMean` whenever `Options::scale` is set (the default); the returned
`Solution::scaling_applied` says whether the gate fired on this model.
:::

## `solve`

```rust
pub fn solve(lp: &Lp, opts: &Options) -> Solution
```

The default composition, with presolve and scaling applied per `opts`. This is what you want unless
you have a reason not to.

## `solve_with_approach`

```rust
pub fn solve_with_approach(lp: &Lp, opts: &Options, approach: Approach) -> Solution
```

Registry dispatch over named **structural approaches** — whole alternative configurations raced
beside the shipped one, rather than a lever swapped into it. Today there is one arm,
`Approach::Carry`, byte-identical to `solve`. New approaches are added as arms here as they land,
default-off until each is measured a win against the carry.

## Choosing strategies

Three entries let you pin one, two, or three of the pluggable seams. All take their arguments fresh —
the factorization is rebuilt from the starting basis before the first solve.

```rust
use einheit_lp::{Dantzig, Devex, Harris, SparseLu, DenseInverse};
use einheit_lp::simplex::{Options, solve_with, solve_with_pricing, solve_with_ratio_test};

let opts = Options::default();
let m = lp.num_rows();

// Basis only (Devex pricing, standard ratio test).
let a = solve_with(&lp, &opts, SparseLu::new(m));

// Basis + pricer.
let b = solve_with_pricing(&lp, &opts, SparseLu::new(m), Dantzig);

// Basis + pricer + ratio test — full control over all three.
let c = solve_with_ratio_test(&lp, &opts, SparseLu::new(m), Devex::new(), Harris::default());
```

Available implementations:

| Seam | Trait | Implementations |
| --- | --- | --- |
| Factorization | `Basis` | `SparseLu` (the default), `DenseInverse` (a reference oracle) |
| Primal pricing | `Pricing` | `Devex`, `Dantzig` |
| Primal ratio test | `RatioTest` | `Standard`, `Harris`, `Expand` |
| Dual pricing | `DualPricer` | `DualSteepestEdge`, `DualDantzig` |
| Dual ratio test | `DualRatioTest` | `DualBfrtRatio`, `DualTextbookRatio` |
| Dual phase 1 | `DualPhase1` | `BoundFlipPhase1`, `CostShiftPhase1` |
| Orchestrator | `Runtime` | `Serial` |
| Scaling | `Scaler` | `GeometricMean` |
| Presolve | `Presolver` | `DefaultPresolve` |

The dual-side seams are selected through `Options` (`driver`, `edge_weight`, `dual_phase1`) rather
than passed as arguments; the runtime selectors are erased to those types internally.

## Scaling

```rust
pub fn solve_with_scaler<S: Scaler>(lp: &Lp, opts: &Options, scaler: &S) -> Solution

pub fn solve_scaled<S: Scaler, F: FnOnce(&Lp) -> Solution>(
    lp: &Lp, scaler: &S, solve_fn: F,
) -> Solution
```

`solve_with_scaler` scales and then solves with the default basis/pricer/ratio test.
`solve_scaled` is the **choke point**: it lets you scale the model you hand to *your own* inner
solve, which is what the CLI's `--scale` path does.

```rust
use einheit_lp::{Devex, GeometricMean, SparseLu};
use einheit_lp::simplex::{solve_scaled, solve_with_pricing};

let sol = solve_scaled(&lp, &GeometricMean::default(), |m| {
    solve_with_pricing(m, &opts, SparseLu::new(m.num_rows()), Devex::new())
});
```

When the scaler declines — an already-balanced matrix, or the conditioning gate rejecting — the
original model is solved with **no clone and no unscale**, so the common case pays only the factor
computation.

## Presolve

```rust
pub fn solve_with_presolve<F: Fn(&Lp) -> Solution>(
    lp: &Lp, enabled: bool, solve_fn: F,
) -> Solution
```

Runs the presolver, solves the reduced model with your closure, and lifts the reduced primal back to
the original space through the reduction log — so the returned `Solution` is always in original
coordinates, with its objective re-reported on the original model. When presolve *proves*
infeasibility it returns `Status::Infeasible` with no solve at all.

:::danger[Your closure must size its own basis]
The reduced model has fewer rows than the original. Size the basis from the `Lp` you are handed, not
from the outer one:

```rust
// Correct:
solve_with_presolve(&lp, true, |m| solve_with(m, &opts, SparseLu::new(m.num_rows())));

// Wrong — the basis is sized for the original model:
let basis_rows = lp.num_rows();
solve_with_presolve(&lp, true, |m| solve_with(m, &opts, SparseLu::new(basis_rows)));
```

This is the contract that keeps the solver presolve-agnostic: it only ever sees the model it is
given.
:::

## Warm start

```rust
pub struct WarmStart<'a> {
    pub basis: &'a [BasisStatus],            // length n + m: structurals then logicals
    pub bound_changes: &'a [(usize, f64, f64)], // absolute (col, lo, hi), col < n
}

pub fn reoptimize(lp: &Lp, warm: &WarmStart, opts: &Options) -> Solution
```

Re-solve under changed column bounds by **dual warm-start** from a parent basis. The caller owns the
model; this call restores the basis, applies the new bounds, and skips phase 1. It is what a
branch-and-bound engine calls at every node, and what you call when your own loop changes bounds.

```rust
use einheit_lp::simplex::{Options, WarmStart, reoptimize, solve};
use einheit_lp::Driver;

let opts = Options { driver: Driver::Dual, ..Options::default() };
let parent = solve(&lp, &opts);

// Branch: x_3 ≥ 4.
let child = reoptimize(
    &lp,
    &WarmStart { basis: &parent.var_status, bound_changes: &[(3, 4.0, f64::INFINITY)] },
    &opts,
);
```

Three things to know:

- **`opts.driver` must be `Driver::Dual`** — the function asserts it. Skipping phase 1 on a
  dual-feasible parent basis is the entire point.
- **No presolve, no scaling.** The caller owns the model space, and the basis you pass has to be
  expressed in it.
- **`warm.basis` is `Solution::var_status` of the parent solve**, verbatim — length `n + m`,
  structurals then logicals.

`bound_changes` are **absolute** bounds, not deltas: `(col, lo, hi)` overrides that column's bounds
outright.

## Reflection

```rust
pub fn carry_composition() -> &'static str
```

Returns the shipped composition string — the same value `--stats` prints as `stats.composition`,
without running a solve.
