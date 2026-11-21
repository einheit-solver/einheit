//! **Regression guard — bound-flip phase-1 singular-synthetic fallback.**
//!
//! Bound-flip phase 1 builds a synthetic-bound subproblem whose box table collapses a *boxed*
//! variable (both true bounds finite) to a degenerate `[0,0]` point box. On a small degenerate LP —
//! a 2-col × 1-row Maximize with one boxed structural and a single *range* row — that synthetic basis
//! stalls before any pivot, and pre-fix the dual+bound-flip solve surfaced a **false `IterationLimit`
//! with a `NaN` objective** on a feasible bounded LP. (Latent while bound-flip was opt-in; surfaced by
//! the promotion of bound-flip to the default carry, caught by `presolve_property`'s fuzz at trial
//! 306.) The fix is a pure robustness fallback: when bound-flip phase 1 cannot reach a dual-feasible
//! handoff, the solve retries via the robust cost-shifting phase 1, which solves this LP in one
//! pivot. This pins that the *exact* failing instance now reaches the published optimum under
//! bound-flip phase 1 — and that the bound-flip and cost-shift arms agree (the fallback lands the right
//! answer, REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)).

use crate::common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent};
use einheit::lp::simplex::{Driver, DualPhase1Mode, EdgeWeightMode, Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::{Model, Sense};

/// The exact reduced LP from `presolve_property` trial 306 (LCG seed `0x9E50_1E50_0609_2026`), the
/// minimal reproducer: 2 cols × 1 row, Maximize. x0 ∈ [0, 2.547], x1 ∈ [0.673, 4.150] (x1 boxed); a
/// single *range* row −7.7236 ≤ −0.8911·x0 − 1.8612·x1 ≤ −3.5219. Built directly so the regression
/// does not depend on the fuzz generator's internals.
fn trial_306_reduced() -> Model {
    Model {
        name: "boundflip-singular-306".into(),
        sense: Sense::Maximize,
        obj: vec![-2.299_335_707_808_229, -1.281_841_549_372_906_3],
        obj_offset: 1.943_362_890_300_030_2,
        col_ptr: vec![0, 1, 2],
        row_idx: vec![0, 0],
        val: vec![-0.891_105_362_020_514_9, -1.861_233_941_030_837_6],
        col_lower: vec![0.0, 0.672_815_259_634_209_9],
        col_upper: vec![2.547_014_304_906_778, 4.149_709_985_935_742_5],
        row_lower: vec![-7.723_581_071_258_203],
        row_upper: vec![-3.521_924_701_520_052],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into()],
    }
}

fn dual_solve(lp: &Model, phase1: DualPhase1Mode) -> einheit::lp::solution::Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualDantzig,
            dual_phase1: phase1,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// The load-bearing regression: bound-flip phase 1 must reach the published optimum on the singular
/// synthetic-basis instance — never a false `IterationLimit`/`NaN`. The cost-shifting arm is the oracle
/// (it always solved this LP); the fallback makes bound-flip agree.
#[test]
fn boundflip_phase1_solves_singular_synthetic_via_fallback() {
    let lp = trial_306_reduced();

    let costshift = dual_solve(&lp, DualPhase1Mode::CostShift);
    assert_eq!(
        costshift.status,
        Status::Optimal,
        "cost-shifting phase 1 (the oracle) must solve this LP Optimal"
    );

    let boundflip = dual_solve(&lp, DualPhase1Mode::BoundFlip);
    assert_eq!(
        boundflip.status,
        Status::Optimal,
        "bound-flip phase 1 must reach Optimal via the fallback, not a false IterationLimit \
         (got {:?})",
        boundflip.status
    );
    assert!(
        boundflip.objective.is_finite(),
        "bound-flip objective must be finite (pre-fix it was NaN): {}",
        boundflip.objective
    );
    assert_close(
        boundflip.objective,
        costshift.objective,
        OPT_TOL,
        "bound-flip (via fallback) optimum vs the cost-shift oracle",
    );
    assert_feasible_and_consistent(&lp, &boundflip);
}
