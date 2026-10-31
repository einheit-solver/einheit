//! **Presolve must never be stricter than the simplex it feeds.**
//!
//! Presolve judged box emptiness at `FIX_TOL = 1e-9` while `Options::feasibility_tol` ships at
//! `1e-7`, i.e. **100× stricter than the engine downstream of it**. A box crossing by less than the
//! simplex's own primal-feasibility tolerance is numerical slop in the data, not a proof — the
//! simplex would accept such a point — so reporting `Infeasible` there is a *wrong answer*, and in
//! branch and bound a wrong answer that **prunes a subtree which may contain the optimum**
//! (Einheit is a racing MIP solver — the project's north star and values page.: "when Einheit claims optimal, it is optimal").
//!
//! **Where it came from.** The first presolve-on Marathon standing
//! (2026-08-10-marathon-first-standing (Where does the carry stand on the full Marathon cross-section, and if it is worse, why?)) recorded five einheit FAILs, all on node LPs of
//! `neos-4387871-tavua` at dive depths 8-10. Each reported `Infeasible` with **zero simplex
//! iterations**; each solves to HiGHS's objective with `lp.simplex.presolve.mode = "off"`. The instrumented cause:
//! an equality row whose sides are exactly `13` carries a column bound of `12.999999987` — node
//! bounds descend from a *fractional LP solution*, so the data itself carries ~1e-8 slop, orders
//! larger than anything float accumulation would produce. Bound propagation derived a lower bound
//! of `+1.3e-8` for a column branched to an upper bound of `0`, and a `1.3e-8` crossing was called
//! a proof.
//!
//! **Why this gate is synthetic.** Those five node LPs live in a gitignored benchmark cache, which is
//! gitignored and built by `just bench-prep-node`. A test that skips when they are absent is a test
//! that passes vacuously in CI, so the reproducer is reconstructed in-code at the exact magnitudes
//! that bit — and it is checked to FAIL against the pre-fix tolerance, which is what the
//! `beyond_tolerance_is_still_proved_infeasible` case pins from the other side: the fix must
//! narrow the conclusion, never disable it.

use crate::common;

use common::{OPT_TOL, assert_close};
use einheit::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::{Lp, Sense};

const INF: f64 = f64::INFINITY;

/// The shipped simplex primal-feasibility tolerance (`simplex/options.rs`). Presolve's
/// infeasibility conclusions are pinned to it; if this default ever moves, this gate should be
/// re-read rather than silently re-baselined.
const SHIPPED_FEAS_TOL: f64 = 1e-7;

/// The crossing magnitude from the failing node LP (`13` vs an upper bound of `12.999999987`).
const NODE_SLOP: f64 = 1.3e-8;
/// A crossing three orders ABOVE the tolerance — a genuine contradiction.
const REAL_CONTRADICTION: f64 = 1e-4;

// The two arms only mean anything if they sit on OPPOSITE sides of the engine's tolerance. Pinned
// at compile time rather than asserted at run time: if a future edit moves either magnitude (or
// `SHIPPED_FEAS_TOL` drifts from the simplex default), this file stops building instead of quietly
// testing the same side twice.
const _: () = assert!(NODE_SLOP < SHIPPED_FEAS_TOL);
const _: () = assert!(REAL_CONTRADICTION > SHIPPED_FEAS_TOL);

/// `x0 + x1 = rhs` with `x0` branched shut at `[0, 0]` and `x1` capped just below `rhs`.
///
/// Propagation derives `imp_lo(x0) = rhs - upper(x1) > 0 = upper(x0)`, so the box crosses by
/// exactly `slop`. This is the shape reduced to two columns; `slop` selects whether the
/// crossing is below the engine's feasibility tolerance (noise) or above it (a real proof).
fn crossing_by(slop: f64) -> Lp {
    let rhs = 13.0;
    Lp {
        name: "presolve-1492".into(),
        sense: Sense::Minimize,
        obj: vec![1.0, 0.0],
        obj_offset: 0.0,
        // CSC: column 0 hits row 0, column 1 hits row 0.
        col_ptr: vec![0, 1, 2],
        row_idx: vec![0, 0],
        val: vec![1.0, 1.0],
        col_lower: vec![0.0, 0.0],
        col_upper: vec![0.0, rhs - slop],
        row_lower: vec![rhs],
        row_upper: vec![rhs],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into()],
    }
}

fn presolve_status(lp: &Lp) -> PresolveStatus {
    DefaultPresolve::default().presolve(lp).status
}

#[test]
fn crossing_within_the_engines_feasibility_tolerance_is_not_a_proof() {
    // The exact magnitude from the failing node LP: 13 vs an upper bound of 12.999999987.
    let lp = crossing_by(NODE_SLOP);

    // Presolve must not claim a proof it does not have.
    assert_ne!(
        presolve_status(&lp),
        PresolveStatus::Infeasible,
        "presolve declared Infeasible on a box crossing by 1.3e-8, which is 7.7x INSIDE the \
         simplex's own feasibility tolerance — the engine would accept such a point "
    );

    // ...and the production path agrees with the no-presolve oracle, which is the contract that
    // actually matters: presolve changes speed, never the answer.
    let oracle = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    let with_presolve = solve(
        &lp,
        &Options {
            presolve: PresolveMode::On,
            ..Options::default()
        },
    );
    assert_eq!(oracle.status, Status::Optimal, "oracle must solve this LP");
    assert_eq!(
        with_presolve.status,
        Status::Optimal,
        "presolve-on disagreed with the presolve-off oracle on a solvable LP "
    );
    assert_close(
        with_presolve.objective,
        oracle.objective,
        OPT_TOL,
        "presolve-on objective vs the no-presolve oracle",
    );
}

#[test]
fn beyond_tolerance_is_still_proved_infeasible() {
    // NON-VACUITY, the other half of the fix: widening the tolerance must not disable the
    // detection. A crossing three orders ABOVE the engine's tolerance is a genuine contradiction
    // and presolve must still prove it without solving.
    let lp = crossing_by(REAL_CONTRADICTION);
    assert_eq!(
        presolve_status(&lp),
        PresolveStatus::Infeasible,
        "presolve stopped proving a REAL infeasibility — the fix must narrow the conclusion, \
         not remove it"
    );
}

#[test]
fn the_crossed_column_is_fixed_inside_the_tolerance_not_left_inverted() {
    // A box that crosses within tolerance must be collapsed, never handed to the simplex inverted
    // (lower > upper), which is a state no downstream stage is written to expect.
    let lp = crossing_by(NODE_SLOP);
    let res = DefaultPresolve::default().presolve(&lp);
    assert_ne!(res.status, PresolveStatus::Infeasible);
    for (j, (&lo, &hi)) in res
        .model
        .col_lower
        .iter()
        .zip(res.model.col_upper.iter())
        .enumerate()
    {
        assert!(
            lo <= hi,
            "column {j} left with an inverted box after presolve: [{lo}, {hi}]"
        );
    }
}

#[test]
fn a_genuinely_infeasible_model_is_unaffected() {
    // The ordinary infeasible case must keep behaving exactly as before: a flatly contradictory
    // bound pair is proved without a solve, at any tolerance.
    let lp = Lp {
        name: "flatly-infeasible".into(),
        sense: Sense::Minimize,
        obj: vec![1.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 1],
        row_idx: vec![0],
        val: vec![1.0],
        col_lower: vec![5.0],
        col_upper: vec![INF],
        row_lower: vec![-INF],
        row_upper: vec![1.0], // x >= 5 and x <= 1
        col_type: Vec::new(),
        col_names: vec!["x0".into()],
        row_names: vec!["c0".into()],
    };
    assert_eq!(presolve_status(&lp), PresolveStatus::Infeasible);
}
