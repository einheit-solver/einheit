---
title: Reading a Solution
description: What einheit::solve returns, and the simplex's Solution — status, the answer, the warm-start state, and every diagnostic counter.
sidebar:
  order: 4
---

`einheit::solve` returns an `einheit::Solution`, the same type whichever engine ran. Its first
section below covers it. The rest of the page covers the simplex's own `einheit::lp::Solution`, which
`einheit::lp::solve` returns and `einheit::Solution::lp()` gives access to. Branch and bound's
`einheit::mip::Solution` is on [MILP from Rust](/library/mip/#read-the-solution).

## What `einheit::solve` returns

| Method | Returns |
| --- | --- |
| `status()` | An `einheit::Status`, below. Match on it before reading the rest. |
| `objective()` | The objective in the model's original sense: the optimum, or after a limit stop of branch and bound the best point found. `NaN` when there is no point. |
| `x()` | The point, one value per column. Empty when there is no point. |
| `lp()` | `Some(&einheit::lp::Solution)` when the model was solved by the simplex, `None` otherwise. |
| `mip()` | `Some(&einheit::mip::Solution)` when the model was solved by branch and bound, `None` otherwise. Present with the `mip` feature. |

`einheit::Status` has a variant for every outcome of either engine. `Status::as_str()` gives the
token in the second column, the same token the Python bindings report.

| Variant | Token | Meaning |
| --- | --- | --- |
| `Optimal` | `optimal` | Solved to a proven optimum. |
| `Infeasible` | `infeasible` | Proven to have no feasible point, or no integer-feasible point. |
| `Unbounded` | `unbounded` | Proven unbounded. |
| `Feasible` | `feasible` | An einheit_form model solved to a validated point that is not proven optimal, for example by an algorithm that does not prove optimality. |
| `Bound` | `bound` | An einheit_form model solved with a declared relaxation picked: the optimum is a bound on the model's, and the point need not be feasible for it. |
| `IterationLimit` | `iteration_limit` | The simplex stopped at `max_iters`. |
| `TimeLimit` | `time_limit` | The time limit expired before the solve concluded. |
| `NodeLimit` | `node_limit` | Branch and bound stopped at its node limit. |
| `GapLimit` | `gap_limit` | Branch and bound closed the gap to `mip_gap`. The point is within that gap of the optimum, not proven optimal. |
| `MemoryLimit` | `memory_limit` | Branch and bound stopped at its memory limit. |
| `Stopped` | `stopped` | A [controller](/plugins/callbacks/) stopped the solve. |
| `Unknown` | `unknown` | The solve ended without a conclusion it can name, for example on a numerical failure. |
| `Unsupported` | `unsupported` | The model has integer columns or indicators and the build has no `mip` feature, or an einheit_form model requires a solver einheit does not have. Nothing was solved. |

The simplex reports every limit as `IterationLimit` with a [`StopReason`](#the-verdict).
`einheit::Status` reads that reason: an iteration cap is `IterationLimit`, a time limit
`TimeLimit`, a controller's stop `Stopped`, and any other reason `Unknown`.

## The simplex's `Solution`

`einheit::lp::Solution` carries four kinds of thing: **the verdict**, **the answer**, **the warm-start state**,
and **diagnostics**. Only the first two matter for solving a model. The warm-start state lets a
caller re-solve after a bound change, as a branch-and-bound code does at every node, and the
diagnostics report what the solve did.

### The verdict

The simplex's verdict is an `einheit::lp::Status`:

```rust
pub enum Status {
    Optimal,          // solved to a proven optimum within tolerances
    Infeasible,       // proven to have no feasible point
    Unbounded,        // feasible, objective unbounded in the optimization direction
    IterationLimit,   // a resource cap was hit — NOT a proof of anything
}
```

`Status::as_str()` gives the lower-case wire name (`"optimal"`, `"infeasible"`, `"unbounded"`,
`"iteration_limit"`), which is what the CLI and the benchmark adapter print.

`IterationLimit` is deliberately distinct from a proven outcome: it means "no answer within limits",
never a claim about the model. It is **not only** the two caps, though — it is the status for every
non-concluding exit, including numerical ones and a stop asked for by a
[controller](/plugins/callbacks/). `Solution::stop_reason` says which:

```rust
pub enum StopReason {
    Concluded,        // the loop finished on its own; the Status is a real verdict
    IterationCap,     // max_iters
    TimeLimit,        // time_limit
    SingularBasis,    // an unrepairable basis — a numerical failure, no cap reached
    EarlyAbandon,
    TauCostAbort,
    InfeasiblePoint,  // reached Optimal, then failed the final feasibility audit
    RefactorChurn,    // the factorization was rebuilt on most pivots — a numerical failure
    Stopped,          // a controller asked the solve to stop; `stopped_by` names it
    Unattributed,
}
```

`InfeasiblePoint` is the one worth knowing about: a solve can run to `Optimal` and still be
reported `IterationLimit`, because the returned point failed the audit. Read `stop_reason` before
treating an `IterationLimit` as a timeout.

### The answer

| Field | Type | Notes |
| --- | --- | --- |
| `status` | `Status` | What the solve concluded. |
| `objective` | `f64` | The optimum in the model's **original** sense. `NaN` unless `Optimal`. |
| `x` | `Vec<f64>` | Primal values, length `n`. Populated when `Optimal`. |
| `iters` | `u64` | Simplex iterations performed. |
| `work` | `u64` | The work the solve did, in deterministic units: one per element each pass over a vector, the matrix or a candidate list reads, plus the factorization's own count. The same solve reports the same count on every run. |
| `farkas_ray` | `Option<Vec<f64>>` | An infeasibility certificate, length `m`: a `y` with `yᵀA ≤ 0 < yᵀb`. `Some` only when the **dual** driver concludes `Infeasible`. |
| `row_duals` | `Vec<f64>` | The row duals `y` at the final basis, `Bᵀy = c_B`. Empty on every outcome but `Optimal`. |
| `stop_reason` | `StopReason` | Why the loop stopped. See [the verdict](#the-verdict). |
| `dualized` | `bool` | `true` when the solve ran on the LP dual and the results were mapped back. Every count on the solution is then the dual form's. |

:::caution[`row_duals` are the SOLVED model's coordinates]
A maximization model negates them, scaling unscales them, and **presolve does not lift them** — so
under presolve they are the reduced model's duals, one per reduced row, not one per row of the model
you handed in. They are not comparable to your own row order unless presolve is off.
:::

```rust
match sol.status {
    Status::Optimal => println!("{:.9} in {} iterations", sol.objective, sol.iters),
    Status::Infeasible => match &sol.farkas_ray {
        Some(y) => println!("infeasible, certificate of length {}", y.len()),
        None => println!("infeasible"),
    },
    Status::Unbounded => println!("unbounded"),
    Status::IterationLimit => println!("no answer within the caps"),
}
```

Everything is in the **original** model space and sense: presolve is undone, scaling is undone, and
a maximization is converted back from the internal minimization.

You can check a certificate yourself:

```rust
use einheit::lp::simplex::farkas_ray_is_valid;

if let Some(y) = &sol.farkas_ray {
    assert!(farkas_ray_is_valid(&lp, y, opts.feasibility_tol));
}
```

### Re-checking an answer exactly

`einheit::lp::exact` re-checks an answer in exact rational arithmetic, with no tolerance. It is
off the solve path and costs what exact arithmetic costs, so it suits models of up to a few hundred
rows.

```rust
use einheit::lp::exact::{certify_basis, check_point};

// Whether the final basis of a solve run with presolve off is exactly optimal.
certify_basis(&lp, &sol.var_status)?;
// Whether a point satisfies every bound, row and integrality requirement exactly.
let point = check_point(&lp, &sol.x)?;
println!("exact objective {}", point.objective_exact);
```

`certify_basis` recomputes the basic values and the duals of the basis exactly, and fails with the
first condition it breaks: a basic value outside its bounds, or a nonbasic reduced cost whose sign
would improve the objective. Under presolve the basis belongs to the reduced model, so certify a
solve run with presolve off. `check_point` fails with the first bound, row or integrality
requirement the point breaks, however small the violation, and otherwise returns the objective as
the nearest `f64` and exactly as `numerator/denominator`. For a MILP it checks the point, not that
the point is optimal. Both need the `exact` feature, which the default `mip` feature includes.

### The warm-start state

Three fields together form the complete state needed to restore this basis in a child solve — the
state [`reoptimize`](/library/entry-points/#warm-start) consumes.

| Field | Type | Notes |
| --- | --- | --- |
| `var_status` | `Vec<BasisStatus>` | Length `n + m` (structurals then logicals). Feed this straight into `WarmStart::basis`. |
| `basic_vars` | `Vec<usize>` | Length `m`. `basic_vars[i]` is the variable basic in row `i`, indexed into the same `n + m` space. |
| `dse_weights` | `Option<Vec<f64>>` | Final steepest-edge reference weights, length `m`. `Some` only under the dual + DSE path. |

```rust
pub enum BasisStatus {
    Basic,           // in the basis; its row is in Solution::basic_vars
    NonbasicLower,
    NonbasicUpper,
    NonbasicFree,    // both bounds infinite, parked at 0
}
```

`BasisStatus` is deliberately flat — no nested enums — so the state stores densely, at roughly two
bits per variable if packed.

```rust
use einheit::lp::simplex::{WarmStart, reoptimize};

let child = reoptimize(
    &lp,
    &WarmStart { basis: &parent.var_status, bound_changes: &[(3, 4.0, f64::INFINITY)] },
    &opts,
);
```

See [Entry points](/library/entry-points/#warm-start).

### Which composition ran

```rust
pub composition: &'static str,
```

The type name of the monomorphized `(Basis, Pricing, RatioTest, SolveOrchestrator, DualPricer,
DualRatioTest, DualPhase1)` tuple — the seven strategy choices this solve actually ran with. Empty
when presolve concluded without a solve.

This is the field behind `stats.composition`: it names the composition that produced this answer,
so a result can be traced to the code that produced it.

### Diagnostics

None of these change the answer. They report how much work each part of the solve did, and let a
test prove that a code path actually ran.

#### Refactorization

| Field | Notes |
| --- | --- |
| `refactorizes` | **Total** from-scratch factorizations, counted at a single choke point. |
| `residual_refactorizes` | Fired by the drift trigger. |
| `eta_budget_refactorizes` | Forced by the update budget or a singular update. |
| `other_refactorizes` | Everything else — cycle-breaks, drift retries, the synthetic clock. |
| `singular_repairs` | Rank-completion repairs. |
| `lu_fill_peak` / `lu_fill_sum` | Peak and sum of `nnz(L) + nnz(U)` over rebuilds. Mean = `sum / refactorizes`. |
| `xb_resyncs` | Long-chain basic-value resyncs. |

The trigger set **partitions**:

```text
refactorizes == 1 (startup) + residual + eta_budget + other
```

`singular_repairs` is **not** part of that sum — a repair is an *overlay* on whichever trigger
fired, so it is orthogonal rather than a fifth trigger.

#### Solve routing, updates, pricing

| Field | Notes |
| --- | --- |
| `col_ftran_sparse_routes` | Entering-column FTRANs that took the sparse route. |
| `adj_guard_relaxed_patches` | Patches the stricter guard would have declined. |
| `append_updates` | Append-scheme firings (`0` under the default). |
| `packed_updates` | Packed-scheme firings (`0` under `lp.simplex.factorization.update.scheme = "carry"` or `append`). |
| `chuzr_set_scans` | Candidate-set CHUZR scans (`0` under the default). |
| `dse_rechooses` | CHUZR re-choices from a rejected cheap weight. |
| `dse_recomputes` | Exact whole-vector weight recomputes. |
| `dse_batched_recomputes` | Of those, how many used the blocked kernel. |
| `dse_refactor_sweeps` | Sustain sweeps across a rebuild. |
| `positive_edge_overrides` | Pivots where the compatibility filter overrode the DSE choice. |

#### Ratio test, phase 1, start construction

| Field | Notes |
| --- | --- |
| `bound_flips` / `bound_flip_steps` | Long-step flips and the pivots that took them. |
| `bound_flip_phase1_fell_back` | Did the abandon window trip and hand off to cost-shift? |
| `bound_flip_handoff_iters` | Post-handoff iterations spent. |
| `dual_cycle_breaks` | Visited-basis taboo fires. |
| `crash_seated` | Structural columns the crash basis seated. `0` = it never fired. |
| `crash_abandoned` | A singular crash basis was abandoned to the all-logical start. |
| `node_shape_route` | `Off` \| `Carry` \| `Crash` — how the selector routed, when armed. |

:::tip[Use these as non-vacuity checks]
A counter reading `0` on a run you expected to exercise an option means the option **never ran**,
and any conclusion drawn from that run is vacuous. This is the most common way a "the option made
no difference" result turns out to be measuring nothing at all.
:::

#### Per-phase breakdown

```rust
pub struct PhaseStats { pub iters: u64, pub wall_secs: f64, pub refactorizes: u64 }
pub struct PhaseBreakdown { pub phase1: PhaseStats, pub dual_loop: PhaseStats, pub primal2: PhaseStats }
```

The counter-to-loop mapping depends on the driver **and** the phase-1 mode, and the names are not
literal under the default configuration — `primal2` counts a *dual* loop there. The full mapping is
on [Output & statistics](/cli/output/#per-phase-breakdown).

#### Feature-gated counters

A build with the `stats` Cargo feature adds validation-BTRAN density fields, the bound-flipping
ratio test's breakpoint accounting, and CHUZR sweep timing. They do not exist in a default build —
the field, the increment, and the scan that feeds it all compile out. See
[Cargo features](/install/features/#stats).
