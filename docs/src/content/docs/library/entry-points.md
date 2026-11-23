---
title: Entry points
description: The simplex's entry points in einheit::lp — the default solve, the value ladder, the pipeline combinators, and dual warm-start.
sidebar:
  order: 2
---

This page covers the simplex's entry points, in `einheit::lp`. To solve a model without choosing
an engine, use `einheit::solve` (see the [Overview](/library/embedding/)); it calls `solve` below
for a model without integer columns.

`solve` runs the shipped composition. The other entry points exist because every strategy is
swappable, and a caller sometimes needs to supply a component rather than accept the
default.

## The map

| Entry point | Honours `presolve`? | Scales? | You choose |
| --- | --- | --- | --- |
| `solve` | **yes** | **yes** | the components the selectors on `Options` name |
| `solve_with_basis` | no | no | the basis, as a value |
| `solve_with_pricing` | no | no | basis + pricer, as values |
| `solve_with_ratio_test` | no | no | basis + pricer + ratio test, as values |
| `solve_with_scaler` | no | **yes** | the scaler |
| `solve_scaled` | no | **yes** | the scaler + an inner solve closure |
| `solve_with_presolve` | explicit flag | no | an inner solve closure |
| `reoptimize` | no | no | a warm start (dual only) |

:::caution[Only `solve` reads `Options::presolve` and `Options::scale`]
The `solve_with*` strategy entries run the model they are handed, raw. If you compose your own
pipeline you own the presolve and scaling choke points — which is exactly what the CLI does. Both
fields are ignored on those paths. `solve` scales the *presolved* model whenever `Options::scale`
is set (the default); the returned `Solution::scaling_applied` says whether the scaler fired on
this model.
:::

## `solve`

```rust
pub fn solve(lp: &Model, opts: &Options) -> Solution
```

The default composition, with presolve and scaling applied per `opts`. The dual strategies are read
from `opts` and resolved to components once per solve, before the first pivot. This is what you
want unless you have a reason not to.

### Choosing a component for a strategy

Each strategy of the simplex is filled by one component. The dual strategies are chosen by fields on `Options`;
the primal strategies by the value ladder below.

| Strategy | Chosen by | Components |
| --- | --- | --- |
| Factorization | the value ladder | `SparseLu` (the default), `DenseInverse` (a reference oracle) |
| Primal pricing | the value ladder | `Devex` (the default), `Dantzig` |
| Primal ratio test | `primal_ratio_test`, the value ladder | `Harris` (the default), `Standard`, `Expand` |
| Dual pricing | `edge_weight` | `DualSteepestEdge` (the default), `DualDevex`, `DualDantzig` |
| Dual ratio test | `dual.ratio.bound_flip`, `dual.ratio.movability_screen` | `DualBfrtScreenedRatio` (the default), `DualBfrtRatio`, `DualTextbookRatio` |
| Dual phase 1 | `dual_phase1` | `BoundFlipPhase1` (the default), `CostShiftPhase1` |

```rust
use einheit::lp::simplex::{Options, solve};
use einheit::lp::EdgeWeightMode;

// The shipped composition with Dantzig's rule for the dual pricer.
let opts = Options { edge_weight: EdgeWeightMode::DualDantzig, ..Options::default() };
let sol = solve(&lp, &opts);
assert!(sol.composition.contains("DualDantzig"));
```

`Solution::composition` names the seven per-pivot components the solve ran with.

## A backend by name

To choose the whole solver by name at run time, including a backend another crate supplies, go
through the plugin registry: `einheit::plugin::Registry::solve("simplex", &lp, &opts)`.
The built-in backend `simplex` is `solve`. See [Plugins](/plugins/).

## The value ladder

Three entries take the primal strategies **as constructed values**, positionally, and run the model
raw. The dual strategies are read from `opts`, as `solve` reads them. Use these when you already hold
a constructed strategy — a reference factorization built in a test, for example.

```rust
use einheit::lp::{Dantzig, Devex, Harris, SparseLu, DenseInverse};
use einheit::lp::simplex::{Options, solve_with_basis, solve_with_pricing, solve_with_ratio_test};

let opts = Options::default();
let m = lp.num_rows();

// Basis only (Devex pricing, standard ratio test).
let a = solve_with_basis(&lp, &opts, SparseLu::new(m));

// Basis + pricer.
let b = solve_with_pricing(&lp, &opts, SparseLu::new(m), Dantzig);

// Basis + pricer + ratio test.
let c = solve_with_ratio_test(&lp, &opts, SparseLu::new(m), Devex::new(), Harris::default());
```

The factorization is rebuilt from the starting basis before the first solve, so all arguments
may be passed in fresh.

## Scaling

```rust
pub fn solve_with_scaler<S: Scaler>(lp: &Model, opts: &Options, scaler: &S) -> Solution

pub fn solve_scaled<S: Scaler, F: FnOnce(&Model) -> Solution>(
    lp: &Model, scaler: &S, solve_fn: F,
) -> Solution
```

`solve_with_scaler` scales and then solves with the default basis, pricer and ratio test.
`solve_scaled` is the **choke point**: it lets you scale the model you hand to *your own* inner
solve, which is what the CLI's `lp.simplex.scaling.enabled` path does.

```rust
use einheit::lp::{Devex, GeometricMean, SparseLu};
use einheit::lp::simplex::{solve_scaled, solve_with_pricing};

let sol = solve_scaled(&lp, &GeometricMean::default(), |m| {
    solve_with_pricing(m, &opts, SparseLu::new(m.num_rows()), Devex::new())
});
```

When the scaler declines — an already-balanced matrix, or the conditioning gate rejecting — the
original model is solved with **no clone and no unscale**, so the common case pays only the factor
computation.

## Presolve

```rust
pub fn solve_with_presolve<F: Fn(&Model) -> Solution>(
    lp: &Model, enabled: bool, solve_fn: F,
) -> Solution
```

Runs the shipped presolver, solves the reduced model with your closure, and lifts the reduced
primal back to the original space through the reduction log — so the returned `Solution` is
always in original coordinates, with its objective re-reported on the original model. When
presolve *proves* infeasibility it returns `Status::Infeasible` with no solve at all.

:::danger[Your closure must size its own basis]
The reduced model has fewer rows than the original. Size the basis from the `Model` you are handed, not
from the outer one:

```rust
// Correct:
solve_with_presolve(&lp, true, |m| solve_with_basis(m, &opts, SparseLu::new(m.num_rows())));

// Wrong — the basis is sized for the original model:
let basis_rows = lp.num_rows();
solve_with_presolve(&lp, true, |m| solve_with_basis(m, &opts, SparseLu::new(basis_rows)));
```

This is the contract that keeps the solver presolve-agnostic: it only ever sees the model it is
given. `solve` honours it for you.
:::

## Warm start

```rust
pub struct WarmStart<'a> {
    pub basis: &'a [BasisStatus],            // length n + m: structurals then logicals
    pub bound_changes: &'a [(usize, f64, f64)], // absolute (col, lo, hi), col < n
}

pub fn reoptimize(lp: &Model, warm: &WarmStart, opts: &Options) -> Solution
```

Re-solve under changed column bounds by **dual warm-start** from a parent basis. The caller owns the
model; this call restores the basis, applies the new bounds, and skips phase 1. It is what a
branch-and-bound code calls at every node, and what you call when your own loop changes bounds.

```rust
use einheit::lp::simplex::{Options, PresolveMode, WarmStart, reoptimize, solve};
use einheit::lp::Driver;

// Presolve off: the parent's basis must describe `lp` itself, not a presolved model.
let opts = Options { driver: Driver::Dual, presolve: PresolveMode::Off, ..Options::default() };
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
  expressed in it: solve the parent with `presolve: PresolveMode::Off`, because a presolved solve's
  basis describes a smaller model.
- **`warm.basis` is `Solution::var_status` of the parent solve**, verbatim — length `n + m`,
  structurals then logicals.

`bound_changes` are **absolute** bounds, not deltas: `(col, lo, hi)` overrides that column's bounds
outright. Its dual strategies come from `opts`, resolved exactly as `solve` resolves them.
[Re-solve an LP after changing it](/guides/solving/re-solve/) walks through a complete example.

## Reflection

```rust
pub fn carry_composition() -> &'static str
```

Returns the shipped composition string — the same value `--stats` prints as `stats.composition`
for a default solve — without running a solve. A default solve's `Solution::composition` equals
it.
