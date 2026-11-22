//! **correctness gate — the post-handoff pace check trips early and lands the same optimum.**
//!
//! Companion to [`boundflip_handoff_budget_fallback`], whose fixture and fallback machinery this
//! lever rides: the pace check judges the post-handoff loop's *pace* and shrinks the abandon cap
//! to the current iteration when the loop cannot finish inside the window at its trailing
//! infeasibility-removal rate — so the existing bound-flip → cost-shift fallback fires *early*
//! instead of after the whole abandon window is spent (atrato: 8158 grind pivots → a trip at 2000).
//!
//! ## Why the consts seam
//!
//! The shipped constants (sample every 100 committed pivots, judge after a 1000-pivot warmup over a
//! 1000-pivot trailing window) need a ≥ 2000-pivot post-handoff loop, unreachable on a tiny CI
//! fixture (the transportation fixture grinds ~55). The [`DebugSeams::pace_check_consts`] seam
//! substitutes tiny constants so the trip is reachable; the degenerate fixture's flat
//! primal-infeasibility count makes the trailing rate non-positive, which the projection rule trips
//! unconditionally.
//!
//! ## Non-vacuity
//!
//! `pace_check_trip_iter > 0` on the challenger is the direct observable that the trip fired (and
//! [`pace_check_never_trips_at_production_constants`] pins the inverse: with the seam `None` the
//! fixture can never reach a judged sample, so the lever armed at production constants is the carry
//! on small solves — `trip_iter == 0`, byte-identical status/objective/iters).

use crate::common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent};
use einheit::lp::simplex::{
    DebugSeams, Driver, DualConfig, DualPhase1Mode, EdgeWeightMode, Options, PresolveMode, solve,
};
use einheit::lp::solution::{Solution, Status};
use einheit::model::{Model, Sense};

/// Tiny pace constants for the gate: sample every 2 committed pivots, judge from pivot 8 on with a
/// 4-pivot trailing window. The fixture's post-handoff loop grinds ~55 degenerate pivots with a flat
/// (often rising) infeasibility count, so the first judged sample reads rate ≤ 0 and trips.
const GATE_CONSTS: (u64, u64, u64) = (2, 4, 4);

/// The fixture: a heavily primal-degenerate boxed `n×n` uniform-cost transportation LP — the
/// post-handoff dual loop walks a long degenerate stretch before certifying, which is the grind the
/// pace check exists to cut short. Optimum `n`.
fn boxed_degenerate_transportation(n: usize) -> Model {
    let cells = n * n;
    let obj = vec![1.0; cells];
    let mut col_ptr = vec![0usize; cells + 1];
    let mut row_idx = Vec::with_capacity(2 * cells);
    let mut val = Vec::with_capacity(2 * cells);
    for i in 0..n {
        for j in 0..n {
            row_idx.push(i);
            val.push(1.0);
            row_idx.push(n + j);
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

/// Solve under the dual driver with bound-flip phase 1, the pace check armed or not, and the consts
/// seam. Presolve off (presolve would reshape the degeneracy the fixture relies on).
fn dual_solve(lp: &Model, pace_check: bool, consts: Option<(u64, u64, u64)>) -> Solution {
    dual_solve_arming(lp, pace_check, consts, false)
}

fn dual_solve_arming(
    lp: &Model,
    pace_check: bool,
    consts: Option<(u64, u64, u64)>,
    peak_arming: bool,
) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual_phase1: DualPhase1Mode::BoundFlip,
            phase1_pace_check: pace_check,
            phase1_pace_peak_arming: peak_arming,
            debug: DebugSeams {
                pace_check_consts: consts,
                ..DebugSeams::default()
            },
            // ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve): the perturbed handoff dissolves the fixture's degenerate grind, so the pace
            // check has nothing to trip on under the shipped default — pinned to the pre-flip
            // carry so this gate keeps judging the pace-check mechanism itself.
            dual: DualConfig {
                perturb_on_boundflip_phase1: false,
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// **The load-bearing gate.** With the pace check armed at gate constants, the degenerate grind must
/// trip it (`pace_check_trip_iter > 0`), the fallback must engage, and the solve must land the
/// carry's optimum — never a false `IterationLimit`, never a different answer.
#[test]
fn pace_check_trips_and_lands_the_same_optimum() {
    let lp = boxed_degenerate_transportation(10);

    let carry = dual_solve(&lp, false, None);
    assert_eq!(
        carry.status,
        Status::Optimal,
        "the carry must solve the fixture"
    );
    assert_eq!(
        carry.pace_check_trip_iter, 0,
        "the carry must never trip a pace check it does not run",
    );

    let challenger = dual_solve(&lp, true, Some(GATE_CONSTS));
    assert_eq!(
        challenger.status,
        Status::Optimal,
        "the pace-check trip must hand off to the cost-shift fallback and reach Optimal, \
         not a false IterationLimit (got {:?})",
        challenger.status,
    );
    assert!(
        challenger.pace_check_trip_iter > 0,
        "non-vacuity: the pace check never tripped (trip_iter == 0) — the gate is judging the \
         plain path, not the lever; check the consts seam is wired",
    );
    assert_close(
        challenger.objective,
        carry.objective,
        OPT_TOL,
        "pace-check (via fallback) optimum vs the carry",
    );
    assert_feasible_and_consistent(&lp, &challenger);
}

/// **Production-constants inverse.** With the seam `None`, the shipped warmup+window (2000 pivots)
/// is unreachable on the ~55-pivot fixture grind: the lever armed must behave as the carry —
/// no trip, same status, same objective, same iteration count.
#[test]
fn pace_check_never_trips_at_production_constants() {
    let lp = boxed_degenerate_transportation(10);
    let carry = dual_solve(&lp, false, None);
    let armed = dual_solve(&lp, true, None);
    assert_eq!(armed.status, carry.status);
    assert_eq!(
        armed.pace_check_trip_iter, 0,
        "production constants must be unreachable on a ~55-pivot grind",
    );
    assert_eq!(
        armed.iters, carry.iters,
        "no trip ⇒ the identical pivot path"
    );
    assert_close(
        armed.objective,
        carry.objective,
        OPT_TOL,
        "lever-armed-but-untripped optimum vs the carry",
    );
}

/// **peak-armed window gate.** Same fixture, same seam constants, the peak-armed variant: the
/// flat census sets its peak at the first sample and never raises it, so the judged region opens
/// `window` pivots later and the rate-≤-0 projection trips through the streak — earlier than the
/// fixed-warmup path, and landing the same optimum via the same fallback.
#[test]
fn peak_arming_trips_and_lands_the_same_optimum() {
    let lp = boxed_degenerate_transportation(10);
    let carry = dual_solve(&lp, false, None);
    let v2 = dual_solve_arming(&lp, true, Some(GATE_CONSTS), true);
    assert_eq!(
        v2.status,
        Status::Optimal,
        "the peak-armed trip must reach Optimal via the fallback (got {:?})",
        v2.status,
    );
    assert!(
        v2.pace_check_trip_iter > 0,
        "non-vacuity: the peak-armed check never tripped — peak tracking or the judged-region \
         predicate is broken",
    );
    let v1 = dual_solve_arming(&lp, true, Some(GATE_CONSTS), false);
    assert!(
        v2.pace_check_trip_iter <= v1.pace_check_trip_iter,
        "peak arming must never trip LATER than the fixed warmup on a flat census (v2 {} > v1 {})",
        v2.pace_check_trip_iter,
        v1.pace_check_trip_iter,
    );
    assert_close(
        v2.objective,
        carry.objective,
        OPT_TOL,
        "peak-armed pace check (via fallback) optimum vs the carry",
    );
    assert_feasible_and_consistent(&lp, &v2);
}
