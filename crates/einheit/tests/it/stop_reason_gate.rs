//! **— every `IterationLimit` exit names why it stopped.**
//!
//! `Status::IterationLimit` is the single "did not finish" wire status and it covers four quite
//! different endings: the iteration cap, the wall deadline, an unrepairable singular basis, and the
//! internal early-abandon. Reporting all four as an iteration limit cost real diagnostic time
//! on, where `pilot87` claimed one having used 337k of a 5,000,000 iteration budget and 215 s
//! of a 600 s deadline — neither limit reached.
//!
//! These tests pin the two reasons that can be produced deterministically without a pathological
//! instance. `SingularBasis` and `EarlyAbandon` are exercised by their own existing gates
//! (`boundflip_phase1_singular_fallback.rs`, `boundflip_handoff_budget_fallback.rs`); what is
//! pinned here is that the *reason machinery* reports what actually happened rather than defaulting.
//!
//! The **wire status is deliberately unchanged** — `einheit-py` documents and tests exactly four
//! values and the benchmark harness buckets on the string, so the reason rides beside it.

use einheit::lp::simplex::{Options, solve_with_basis};
use einheit::lp::{SparseLu, Status, StopReason};
use einheit::model::mps::parse_mps;

/// A model big enough that a 5-iteration cap genuinely bites.
const MODEL: &str = "\
NAME          CAPME
ROWS
 N  COST
 L  C1
 L  C2
 L  C3
COLUMNS
    X1        COST          -1.0   C1             1.0
    X1        C2             2.0   C3             1.0
    X2        COST          -2.0   C1             3.0
    X2        C2             1.0   C3             2.0
    X3        COST          -1.5   C1             2.0
    X3        C2             3.0   C3             1.0
RHS
    RHS       C1            12.0   C2            18.0
    RHS       C3            10.0
ENDATA
";

#[test]
fn a_concluded_solve_reports_concluded() {
    let lp = parse_mps(MODEL).expect("parse");
    let sol = solve_with_basis(&lp, &Options::default(), SparseLu::new(lp.num_rows()));
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(
        sol.stop_reason,
        StopReason::Concluded,
        "a solve that reached an optimum has no stop reason"
    );
}

#[test]
fn an_exhausted_iteration_cap_reports_the_cap() {
    let lp = parse_mps(MODEL).expect("parse");
    let opts = Options {
        max_iters: 1,
        ..Options::default()
    };
    let sol = solve_with_basis(&lp, &opts, SparseLu::new(lp.num_rows()));
    assert_eq!(sol.status, Status::IterationLimit);
    assert_eq!(
        sol.stop_reason,
        StopReason::IterationCap,
        "the one ending the wire status names correctly must still say so"
    );
}

#[test]
fn an_expired_deadline_reports_the_deadline_not_the_cap() {
    // The distinction that matters: the iteration cap is nowhere near spent, so a reason derived
    // by "did we run out of iterations?" would mislabel this exactly the way the old status did.
    let lp = parse_mps(MODEL).expect("parse");
    let opts = Options {
        max_iters: 5_000_000,
        time_limit: Some(0.0),
        ..Options::default()
    };
    let sol = solve_with_basis(&lp, &opts, SparseLu::new(lp.num_rows()));
    assert_eq!(sol.status, Status::IterationLimit);
    assert_eq!(
        sol.stop_reason,
        StopReason::TimeLimit,
        "an expired deadline must not be reported as an iteration cap"
    );
    assert!(
        sol.iters < opts.max_iters,
        "precondition: the iteration cap was not actually reached ({} of {})",
        sol.iters,
        opts.max_iters
    );
}

#[test]
fn the_wire_status_set_is_unchanged() {
    // The contract einheit-py documents and tests, and the harness buckets on. Widening it is a
    // deliberate versioned change, not a side effect of adding a reason.
    assert_eq!(Status::Optimal.as_str(), "optimal");
    assert_eq!(Status::Infeasible.as_str(), "infeasible");
    assert_eq!(Status::Unbounded.as_str(), "unbounded");
    assert_eq!(Status::IterationLimit.as_str(), "iteration_limit");
}

#[test]
fn every_reason_has_a_distinct_wire_name_and_description() {
    let all = [
        StopReason::Concluded,
        StopReason::IterationCap,
        StopReason::TimeLimit,
        StopReason::SingularBasis,
        StopReason::EarlyAbandon,
        StopReason::InfeasiblePoint,
        StopReason::RefactorChurn,
        StopReason::Unattributed,
    ];
    let names: std::collections::HashSet<_> = all.iter().map(|r| r.as_str()).collect();
    assert_eq!(names.len(), all.len(), "wire names must be distinct");
    let descs: std::collections::HashSet<_> = all.iter().map(|r| r.describe()).collect();
    assert_eq!(descs.len(), all.len(), "descriptions must be distinct");
}
