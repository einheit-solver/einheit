//! **regression — BoundFlip post-handoff early-abandon → cost-shift fallback.**
//!
//! Companion to [`boundflip_phase1_singular_fallback`], which covers the *other* entry into the
//! bound-flip→cost-shift fallback: a **singular synthetic basis** that stalls *before any pivot*. This
//! file covers the **degenerate-grind** entry: the bound-flip phase-1 reaches a dual-feasible handoff
//! fine, but the restored-true-bounds **post-handoff dual phase-2** loop *degenerate-grinds* without
//! converging (the pathology that capped `qap10` / `sct2` / `neos-5107597-kakapo` at the iteration
//! limit). The fix arms an internal early-abandon budget around that post-handoff loop and, when it
//! trips *before* the user's real cap, abandons bound-flip and re-solves via the robust cost-shifting
//! phase 1 — landing the true optimum instead of a false `IterationLimit`.
//!
//! ## Why the abandon-floor seam
//!
//! The production abandon budget is `max(ntot, HANDOFF_ABANDON_FLOOR)` (`20000`), set far above any
//! healthy post-handoff envelope so the carry never trips it — which makes it **unreachable on a tiny
//! CI fixture**. The [`Options::bound_flip_abandon_floor`] test seam overrides the window to
//! exactly `n`, so a small degenerate LP whose post-handoff loop grinds past `n` trips the *internal*
//! budget (`window < max_iters`, so it is the early-abandon path, **not** a genuine user-cap
//! `IterationLimit`) and exercises the fallback on a fast instance.
//!
//! ## Non-vacuity
//!
//! [`fallback_is_load_bearing`] proves the fallback actually fires and is *needed*: with the budget set
//! below the grind (`Some(SMALL_FLOOR)`), the bound-flip post-handoff loop cannot converge within the
//! window, so **without** the fallback it would return `IterationLimit`. That the challenger reaches the
//! cost-shift oracle's optimum is therefore evidence the fallback engaged (the same load-bearing logic
//! as the singular-fallback regression: the LP is built so plain bound-flip *fails* the budget). The
//! fixture is hand-built (`boxed_degenerate_transportation`) and its grind length is measured
//! (`bound_flip_grinds_past_the_floor`) so the gate cannot silently go vacuous if a future change makes
//! the loop converge quickly.

use crate::common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent};
use einheit::lp::simplex::{
    DebugSeams, Driver, DualPhase1Mode, EdgeWeightMode, Options, PresolveMode, solve,
};
use einheit::lp::solution::{Solution, Status};
use einheit::model::{Model, Sense};

/// Abandon-floor override for the challenger: the post-handoff loop on the fixture grinds well past
/// this (measured ~55 iters in [`bound_flip_grinds_past_the_floor`]), so the internal budget trips and
/// the fallback engages — while staying far below `max_iters` (`1e6`), so it is the *early-abandon*
/// path, never a genuine user-cap. Small with headroom: large enough that the handoff's first few
/// pivots don't trip it spuriously, small enough that the grind clearly exceeds it.
const SMALL_FLOOR: u64 = 10;

/// A heavily **primal-degenerate** boxed transportation LP: an `n×n` assignment polytope with a
/// *uniform* cost (every cell `1.0`), all cells boxed `[0, 1]`, every row/column summing to `1`. The
/// uniform cost makes the optimum a whole face (massive primal degeneracy / alternative optima), so the
/// bound-flip true-bounds restore lands a vertex from which the post-handoff dual loop walks many
/// degenerate, zero-length pivots before certifying optimality — the grind, in miniature. Optimum
/// is `n` (each of the `n` rows contributes exactly `1·1`). `n = 10` gives `ntot = 100 + 20 = 120` and a
/// ~55-iter post-handoff grind (measured), comfortably past [`SMALL_FLOOR`].
fn boxed_degenerate_transportation(n: usize) -> Model {
    let cells = n * n;
    let obj = vec![1.0; cells];
    // CSC build: walk columns (cells), each cell `(i,j)` appears in row `i` (supply) and row `n+j`
    // (demand). 2n equality rows total.
    let mut col_ptr = vec![0usize; cells + 1];
    let mut row_idx = Vec::with_capacity(2 * cells);
    let mut val = Vec::with_capacity(2 * cells);
    for i in 0..n {
        for j in 0..n {
            row_idx.push(i); // supply row i
            val.push(1.0);
            row_idx.push(n + j); // demand row n+j
            val.push(1.0);
            col_ptr[i * n + j + 1] = row_idx.len();
        }
    }
    Model {
        name: format!("boxdegen{n}"),
        sense: Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; cells],
        col_upper: vec![1.0; cells],
        row_lower: vec![1.0; 2 * n],
        row_upper: vec![1.0; 2 * n],
        col_type: Vec::new(),
        col_names: (0..cells).map(|k| format!("x{k}")).collect(),
        row_names: (0..2 * n).map(|i| format!("c{i}")).collect(),
    }
}

/// Solve under the dual driver with a chosen phase-1 and abandon-floor override. Presolve off (the raw
/// model — presolve would reshape the degeneracy the fixture relies on). Every other knob is the carry.
fn dual_solve(lp: &Model, phase1: DualPhase1Mode, abandon_floor: Option<u64>) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual_phase1: phase1,
            debug: DebugSeams {
                bound_flip_abandon_floor: abandon_floor,
                ..DebugSeams::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// **The load-bearing regression.** Bound-flip phase 1 with the abandon budget set *below* the
/// post-handoff grind must still reach the optimum — via the cost-shift fallback, never a false
/// `IterationLimit`. The cost-shift arm is the oracle (it solves this LP directly); the fallback makes
/// bound-flip agree. Without the fallback the challenger returns `IterationLimit` (the post-handoff
/// loop cannot converge inside `SMALL_FLOOR` iters), so reaching the oracle optimum proves the fallback
/// engaged.
#[test]
fn fallback_is_load_bearing() {
    let lp = boxed_degenerate_transportation(10);

    let oracle = dual_solve(&lp, DualPhase1Mode::CostShift, None);
    assert_eq!(
        oracle.status,
        Status::Optimal,
        "cost-shifting phase 1 (the oracle) must solve this LP Optimal",
    );

    let challenger = dual_solve(&lp, DualPhase1Mode::BoundFlip, Some(SMALL_FLOOR));
    assert_eq!(
        challenger.status,
        Status::Optimal,
        "bound-flip phase 1 must reach Optimal via the post-handoff early-abandon → cost-shift \
         fallback, not a false IterationLimit (got {:?})",
        challenger.status,
    );
    assert!(
        challenger.objective.is_finite(),
        "bound-flip objective must be finite: {}",
        challenger.objective,
    );
    assert_close(
        challenger.objective,
        oracle.objective,
        OPT_TOL,
        "bound-flip (via fallback) optimum vs the cost-shift oracle",
    );
    assert_feasible_and_consistent(&lp, &challenger);

    // **Right-reason guard.** Prove the optimum was reached *via the fallback*, not by bound-flip
    // converging on its own. When the budget trips, the dispatch resets `iters = 0` and re-solves
    // through cost-shift, so the *final* `iters` reflects only the cost-shift path's work (~`oracle`,
    // measured 23 vs the oracle's 20) — the abandoned ~55-iter bound-flip post-handoff grind is *not*
    // in the count. A challenger that instead solved *without* the fallback would carry that grind
    // (~55 iters). So `iters` well below the grind is direct evidence the fallback fired. This is the
    // mechanic that makes the gate mutation-RED two ways: revert the fallback → `IterationLimit`
    // (the status assert above fires); leave the seam at the inert `max(ntot, n)` (pre-) →
    // the budget never trips, bound-flip solves direct, `iters ≈ 55` ≥ this bound (this assert fires).
    const GRIND_FREE_ITER_BOUND: u64 = 35; // oracle ≈ 20, challenger-via-fallback ≈ 23, grind ≈ 55.
    assert!(
        challenger.iters < GRIND_FREE_ITER_BOUND,
        "bound-flip reached Optimal in {} iters — at or above the post-handoff grind (~55), which \
         means it did NOT take the fallback (the cost-shift re-solve resets iters and lands \
         ≈{} like the oracle). The gate would be passing for the wrong reason — check the fallback \
         actually fired / the abandon-floor seam is the exact-n window, not max(ntot, n).",
        challenger.iters,
        oracle.iters,
    );
}

/// **Non-vacuity arm.** The gate above only means something if the post-handoff loop genuinely grinds
/// *past* [`SMALL_FLOOR`] — otherwise the budget never trips, the fallback never fires, and
/// `fallback_is_load_bearing` would pass on the plain bound-flip path (vacuous). Bound-flip at the
/// **production** floor (`None` → unreachable `max(ntot, 20000)`) solves the fixture *without* the
/// fallback, and its post-handoff loop (`primal2`, which spans the true-bounds dual phase-2 under
/// bound-flip) must exceed `SMALL_FLOOR` — proving that lowering the budget to `SMALL_FLOOR` really does
/// cut the loop short and force the fallback. If a future change makes this loop short, this assert
/// fails loudly instead of letting the gate rot into a no-op.
#[test]
fn bound_flip_grinds_past_the_floor() {
    let lp = boxed_degenerate_transportation(10);
    let production = dual_solve(&lp, DualPhase1Mode::BoundFlip, None);
    assert_eq!(
        production.status,
        Status::Optimal,
        "bound-flip at the production floor solves this LP directly (no fallback needed)",
    );
    let post_handoff = production.phases.primal2.iters;
    assert!(
        post_handoff > SMALL_FLOOR,
        "the bound-flip post-handoff dual loop ran {post_handoff} iters, not > SMALL_FLOOR \
         ({SMALL_FLOOR}) — the fallback gate would be vacuous (the budget never trips). The \
         fixture no longer grinds; rebuild a more degenerate one or lower SMALL_FLOOR.",
    );
}

/// **The abandoned attempt's pivots are counted in the total.** The fallback restarts `iters` at
/// zero so the cost-shift retry gets the whole budget, and a reader of `iters` alone under-reports
/// the solve's work by the abandoned share. `phase1_abandoned_iters` holds that share, and
/// `iters_total` adds it back.
#[test]
fn the_total_counts_the_abandoned_attempts_pivots() {
    let lp = boxed_degenerate_transportation(10);
    let challenger = dual_solve(&lp, DualPhase1Mode::BoundFlip, Some(SMALL_FLOOR));
    assert_eq!(challenger.status, Status::Optimal);
    assert!(challenger.bound_flip_phase1_fell_back, "the fallback fired");
    assert!(
        challenger.phase1_abandoned_iters >= SMALL_FLOOR,
        "the abandoned post-handoff loop committed its pivots: {}",
        challenger.phase1_abandoned_iters
    );
    assert_eq!(
        challenger.iters_total(),
        challenger.iters + challenger.phase1_abandoned_iters
    );
    // Without the fallback every pivot is in `iters`, and the total adds nothing.
    let oracle = dual_solve(&lp, DualPhase1Mode::CostShift, None);
    assert_eq!(oracle.iters_total(), oracle.iters);
}
