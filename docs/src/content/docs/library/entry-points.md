---
title: Entry points
description: The ways into the solver — the default solve, a composition named as a type, the value ladder, the pipeline combinators, and dual warm-start.
sidebar:
  order: 2
---

`solve` runs the shipped composition. The other entry points exist because every strategy is a
swappable seam, and a caller sometimes needs to name the composition rather than accept the
default.

## The map

| Entry point | Honours `presolve`? | Scales? | You choose |
| --- | --- | --- | --- |
| `solve` | **yes** | **yes** | nothing — the shipped composition, with the dual seats read from `Options` |
| `solve_as::<C>` | **yes** | **yes** | every seat, as a type |
| `solve_with_approach` | yes | yes | a named structural approach |
| `solve_with` | no | no | the basis, as a value |
| `solve_with_pricing` | no | no | basis + pricer, as values |
| `solve_with_ratio_test` | no | no | basis + pricer + ratio test, as values |
| `solve_with_scaler` | no | **yes** | the scaler |
| `solve_scaled` | no | **yes** | the scaler + an inner solve closure |
| `solve_with_presolve` | explicit flag | no | an inner solve closure |
| `reoptimize` | no | no | a warm start (dual only) |

There are two doors into the solver. `solve` and the `solve_with*` entries are the **runtime
facade**: `Options` selects among the compositions compiled into the crate. `solve_as` is the
**composition path**: the composition is a type you name, so a strategy of your own can take a
seat. Both doors construct the same monomorphized solver, and `solve_as::<Carry>` under
`Options::default()` produces the same result as `solve`, bit for bit.

:::caution[Only `solve` and `solve_as` read `Options::presolve` and `Options::scale`]
The `solve_with*` strategy entries run the model they are handed, raw. If you compose your own
pipeline you own the presolve and scaling choke points — which is exactly what the CLI does. Both
fields are ignored on those paths. `solve` and `solve_as` scale the *presolved* model whenever
`Options::scale` is set (the default); the returned `Solution::scaling_applied` says whether the
scaler fired on this model.
:::

## `solve`

```rust
pub fn solve(lp: &Lp, opts: &Options) -> Solution
```

The default composition, with presolve and scaling applied per `opts`. The dual-side seats
(`edge_weight`, `dual_phase1`, `dual.ratio.bound_flip`, `dual.ratio.movability_screen`) are read
from `opts` and resolved into types once per solve. This is what you want unless you have a
reason not to.

## `solve_as`

```rust
pub fn solve_as<C: Composition>(lp: &Lp, opts: &Options) -> Solution
```

Runs the composition `C`. A composition is a type implementing `Composition`, which has one
associated type per seat:

| Seat | Trait | What it decides |
| --- | --- | --- |
| `Basis` | `Basis` | the basis factorization |
| `Pricing` | `Pricing` | the primal entering-variable rule |
| `RatioTest` | `RatioTest` | the primal leaving-variable rule |
| `Orchestrator` | `SolveOrchestrator` | how the per-pivot linear algebra is dispatched |
| `DualPricer` | `DualPricer` | the dual leaving-row rule |
| `DualRatioTest` | `DualRatioTest` | the dual ratio test |
| `DualPhase1` | `DualPhase1` | how the dual driver reaches dual feasibility |
| `Scaler` | `Scaler` | the scaler applied when `Options::scale` is set |
| `Presolver` | `Presolver` | the presolver run when `Options::presolve` resolves to on |

`Carry` is the shipped composition. Start from it and override a seat with the matching
adapter — `WithBasis`, `WithPricing`, `WithRatioTest`, `WithOrchestrator`, `WithDualPricer`,
`WithDualRatioTest`, `WithDualPhase1`, `WithScaler`, `WithPresolver`. Each adapter replaces its
own seat and forwards the other eight. Adapters nest, so a composition is a type alias:

```rust
use einheit::lp::simplex::{Carry, Options, WithDualPricer, WithRatioTest, solve_as};
use einheit::lp::{DualDantzig, Harris};

// The carry with Dantzig dual pricing and the Harris ratio test.
type Run = WithRatioTest<WithDualPricer<Carry, DualDantzig>, Harris>;

let sol = solve_as::<Run>(&lp, &Options::default());
```

`compose!` writes the same nest by seat name. The seat names are the associated types in snake
case:

```rust
use einheit::lp::simplex::{Carry, compose};

type Run = compose!(Carry, dual_pricer = DualDantzig, ratio_test = Harris);
```

### Supplying your own strategy

A type takes a seat by implementing the seat's trait and `Strategy`, the constructor the solve
calls to build it:

```rust
use einheit::lp::simplex::{Carry, Options, Strategy, WithDualPricer, solve_as};
use einheit::lp::{DualPricer, Lp};

struct MyPricer;

impl DualPricer for MyPricer {
    type Config = ();
    const USES_EDGE_WEIGHTS: bool = false;
    const USES_STEEPEST_EDGE: bool = false;
    const USES_DEVEX: bool = false;
}

impl Strategy for MyPricer {
    fn fresh(_lp: &Lp, _opts: &Options) -> Self {
        Self
    }
}

let sol = solve_as::<WithDualPricer<Carry, MyPricer>>(&lp, &Options::default());
assert!(sol.composition.contains("MyPricer"));
```

`Strategy::fresh` receives the model the solve runs on — the reduced model when presolve ran — and
the options, so a factorization can size itself and a strategy can read its `Config`.

### What `Options` does on the composition path

`Options` keeps every tolerance, resource limit, pipeline switch (`presolve`, `scale`, `driver`)
and per-strategy `Config`. It no longer decides the identity of the seven per-pivot seats: the
selectors `edge_weight`, `dual_phase1`, `dual.ratio.bound_flip` and
`dual.ratio.movability_screen` are ignored under `solve_as`, because the type has already
answered them. `Solution::composition` reports the composition that ran; it equals
`C::name()` for a solve through `solve_as::<C>`.

### Available implementations

| Seam | Trait | Implementations |
| --- | --- | --- |
| Factorization | `Basis` | `SparseLu` (the default), `DenseInverse` (a reference oracle) |
| Primal pricing | `Pricing` | `Devex`, `Dantzig` |
| Primal ratio test | `RatioTest` | `Standard`, `Harris`, `Expand` |
| Orchestrator | `SolveOrchestrator` | `Serial` |
| Dual pricing | `DualPricer` | `DualSteepestEdge`, `DualDevex`, `DualDantzig` |
| Dual ratio test | `DualRatioTest` | `DualBfrtScreenedRatio` (the default), `DualBfrtRatio`, `DualTextbookRatio` |
| Dual phase 1 | `DualPhase1` | `BoundFlipPhase1`, `CostShiftPhase1` |
| Scaling | `Scaler` | `GeometricMean` |
| Presolve | `Presolver` | `DefaultPresolve`, `IdentityPresolve` |

Every implementation listed implements `Strategy`, so each can take its seat by name.

## `solve_with_approach`

```rust
pub fn solve_with_approach(lp: &Lp, opts: &Options, approach: Approach) -> Solution
```

Registry dispatch over named **structural approaches** — whole alternative configurations raced
beside the shipped one, rather than a lever swapped into it. The registry is an enum because a
runtime caller (the CLI, the bindings) can only name what is compiled in; each arm is a
composition run through `solve_as`. Today there is one arm, `Approach::Carry`, which is `solve`.
New approaches are added as arms as they land, default-off until each is measured a win against
the carry. A composition of your own does not need an arm: run it with `solve_as` directly.

## The value ladder

Three entries take the primal seats **as constructed values**, positionally, and run the model
raw. The dual seats are read from `opts`, as `solve` reads them. Use these when you already hold
a constructed strategy — a reference factorization built in a test, for example. To name a seat
as a type, or to reach the orchestrator and dual seats, use `solve_as`.

```rust
use einheit::lp::{Dantzig, Devex, Harris, SparseLu, DenseInverse};
use einheit::lp::simplex::{Options, solve_with, solve_with_pricing, solve_with_ratio_test};

let opts = Options::default();
let m = lp.num_rows();

// Basis only (Devex pricing, standard ratio test).
let a = solve_with(&lp, &opts, SparseLu::new(m));

// Basis + pricer.
let b = solve_with_pricing(&lp, &opts, SparseLu::new(m), Dantzig);

// Basis + pricer + ratio test.
let c = solve_with_ratio_test(&lp, &opts, SparseLu::new(m), Devex::new(), Harris::default());
```

The factorization is rebuilt from the starting basis before the first solve, so all arguments
may be passed in fresh.

## Scaling

```rust
pub fn solve_with_scaler<S: Scaler>(lp: &Lp, opts: &Options, scaler: &S) -> Solution

pub fn solve_scaled<S: Scaler, F: FnOnce(&Lp) -> Solution>(
    lp: &Lp, scaler: &S, solve_fn: F,
) -> Solution
```

`solve_with_scaler` scales and then solves with the default basis, pricer and ratio test.
`solve_scaled` is the **choke point**: it lets you scale the model you hand to *your own* inner
solve, which is what the CLI's `scaling.enabled` path does.

```rust
use einheit::lp::{Devex, GeometricMean, SparseLu};
use einheit::lp::simplex::{solve_scaled, solve_with_pricing};

let sol = solve_scaled(&lp, &GeometricMean::default(), |m| {
    solve_with_pricing(m, &opts, SparseLu::new(m.num_rows()), Devex::new())
});
```

When the scaler declines — an already-balanced matrix, or the conditioning gate rejecting — the
original model is solved with **no clone and no unscale**, so the common case pays only the factor
computation. On the composition path, `WithScaler<C, S>` puts a scaler in the seat instead.

## Presolve

```rust
pub fn solve_with_presolve<F: Fn(&Lp) -> Solution>(
    lp: &Lp, enabled: bool, solve_fn: F,
) -> Solution
```

Runs the shipped presolver, solves the reduced model with your closure, and lifts the reduced
primal back to the original space through the reduction log — so the returned `Solution` is
always in original coordinates, with its objective re-reported on the original model. When
presolve *proves* infeasibility it returns `Status::Infeasible` with no solve at all. On the
composition path, `WithPresolver<C, P>` puts a presolver in the seat instead.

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
given. `solve_as` honours it for you: `Strategy::fresh` receives the reduced model.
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
use einheit::lp::simplex::{Options, WarmStart, reoptimize, solve};
use einheit::lp::Driver;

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
outright. `reoptimize` runs on the facade side: its dual seats come from `opts`. There is no
composition-path warm start yet.

## Reflection

```rust
pub fn carry_composition() -> &'static str
```

Returns the shipped composition string — `Carry::name()`, the same value `--stats` prints as
`stats.composition` — without running a solve. For any composition `C`, `C::name()` returns the
string a solve through `solve_as::<C>` reports in `Solution::composition`.
