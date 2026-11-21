//! **The dual-side strip gate** — the cost-shift phase 1's strip repairs what it exposes and
//! leaves the answer untouched.
//!
//! The cost-shift phase 1 optimizes a shifted, perturbed problem; at its end everything that is
//! not the true cost (the phase-1 shift, the perturbation, the in-loop shifts) has to be removed.
//! The strip (`Options::costshift_dual_strip`, default on) does it on the dual's own terms, in
//! bounded rounds: strip, re-price at the true costs, flip each boxed wrong-signed column to its
//! other bound, re-shift each one-sided or free one by `−d̄`, and re-solve warm. Only what survives
//! the rounds falls to the primal cleanup. `lp.simplex.method.dual.phase1.cost_shift_strip = false`
//! is the pre-strip path, which hands the whole stripped basis to the cleanup at once.
//!
//! **Why only a hand-built arm is left.** The strip was built for mcsched's Cruise node LP
//! (the committed fixture `node-lp-mcsched-s0-d10.mps`), on which the pre-strip path's primal
//! cleanup ground past a 300,000-pivot cap while the strip converged in about 4,900 pivots. Later
//! presolve and dual-simplex changes moved that model until the pre-strip path converged on it
//! too, under the shipped presolve and under the earlier presolve the gate had pinned to keep it.
//! A sweep on 2026-11-21 found no replacement: 359 models (the committed fixtures, Netlib, and the
//! Mészáros `misc` models under 3 MB), the shipped composition under the cost-shift phase 1, strip
//! on and off, a 30,000-pivot cap. The strip fires on 163 of them, and on none does the pre-strip
//! path cap where the strip converges. The two arms that ran mcsched were retired with that
//! result. The strip stays as the cost-shift path's safety net; this file keeps the arm that
//! proves it engages and repairs correctly.
//!
//! * [`strip_flips_boxed_column_the_strip_exposes`] — a hand-built LP on which the strip must take
//!   a round and repair it with a bound flip, at the true optimum.
//!
//! Correctness, never a specific run (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned
//! solution is feasible and its objective equals the proven optimum within tolerances.)): status,
//! objective and the strip's own counters, never iteration counts or pivot paths.

use crate::common;

use common::{OPT_TOL, assert_close_rel};
use einheit::lp::simplex::{DualPhase1Mode, Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::ModelBuilder;

/// Fast PR-CI arm — the strip's boxed-flip repair, on a hand-built LP where every step is forced:
///
/// `min −x₁ + x₂ + x₃  s.t.  x₁ + x₂ − 2x₃ = 5`, `x₁ ∈ [0, ∞)`, `x₂ ∈ [0, 10]`, `x₃ ∈ [0, 3]`.
///
/// Cold, only the one-sided `x₁` is wrong-signed (`d̄ = −1`, no upper bound) — the cost-shift
/// phase 1 must *shift* it. On the shifted problem `x₁` enters at breakpoint 0 (the strictly
/// smallest ratio — `x₂` prices at 1, `x₃`'s pivotal sign is wrong for the rising row) and the
/// shifted optimum seats `x₁` basic at 5. The strip then moves `y` from 0 to −1, which flips
/// `d̄₃ = 1 − (−1)(−2) = −1` wrong-signed — a **boxed** column, so the repair is a bound flip to
/// `x₃ = 3` and one dual re-solve, landing the true optimum `x₁ = 11, x₂ = 0, x₃ = 3`, objective
/// **−8**. Proves the strip engages (rounds ≥ 1, a flip), and the answer is untouched — cheap
/// enough for PR CI.
#[test]
fn strip_flips_boxed_column_the_strip_exposes() {
    let mut b = ModelBuilder::new().named("costshift-strip-flip");
    let x1 = b.add_var("x1", -1.0, 0.0, f64::INFINITY);
    let x2 = b.add_var("x2", 1.0, 0.0, 10.0);
    let x3 = b.add_var("x3", 1.0, 0.0, 3.0);
    b.add_constraint("r0", &[(x1, 1.0), (x2, 1.0), (x3, -2.0)], 5.0, 5.0);
    let lp = b.build().expect("the strip-flip LP builds");

    let opts = Options {
        dual_phase1: DualPhase1Mode::CostShift,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(&lp, &opts);
    assert_eq!(sol.status, Status::Optimal);
    assert_close_rel(
        sol.objective,
        -8.0,
        OPT_TOL,
        "min −x1 + x2 + x3 on x1 + x2 − 2x3 = 5 (x3 flips to its upper bound)",
    );
    assert!(
        sol.dual_strip_rounds > 0,
        "stripping the one-sided x1's shift must expose x3 wrong-signed and take a strip round \
         (rounds = 0 reads as the strip never engaging — the arm would be vacuous)"
    );
    assert!(
        sol.dual_strip_flips > 0,
        "x3 is boxed, so the strip's repair must be a bound flip (flips = 0 means the repair \
         routed wrong)"
    );
}
