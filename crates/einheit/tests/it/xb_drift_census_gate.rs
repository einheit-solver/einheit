//! **The `x_B` resync drift census** (feature `stats`) — what each resync guard *replaces*.
//!
//! Both `x_B` resync guards recompute the basic values from scratch. The census compares the
//! incrementally-maintained vector against that recompute **before** it is overwritten and buckets
//! the largest per-row difference by decade, so "is this guard doing anything on this model?" is a
//! measurement rather than an inference from whether the answer came out right.
//!
//! Why it is worth a gate: the alternative instrument — waiting for drift to surface as a false
//! `Infeasible`/`Unbounded` — is several decisions downstream of the drift and only fires when the
//! error lands on a comparison that flips. The 2026-06-11 record catalogued exactly that as a
//! lottery over equally-valid floating-point streams, and two later searches for such a case came
//! back empty while the drift itself turned out to be as large as 19.6 on pilot87.
//!
//! * **XBD-1** ([`the_census_accounts_for_every_long_chain_firing`]): on greenbea the long-chain
//!   guard fires, every firing lands in exactly one bucket, and the recorded maximum is consistent
//!   with the highest occupied bucket's floor. A census that silently dropped firings, or reported
//!   a maximum from a bucket nothing occupies, fails here.
//! * **XBD-2** ([`a_well_conditioned_solve_records_no_significant_drift`]): a small dense
//!   well-conditioned LP records nothing above `1e-7` — the complement that keeps XBD-1 from
//!   passing on a census that simply reports everything as large.

#![cfg(feature = "stats")]

use crate::common;

use common::fixture;
use einheit::lp::Sense;
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::ModelBuilder;
use einheit::model::mps::parse_mps;

/// Presolve off, so the guard sees the raw model — the reduced model is a different conditioning
/// problem and the census would be describing something else.
fn engine_opts() -> Options {
    Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

/// The bucket floors the solver uses, lowest first; `None` is the `≤1e-12` bucket, which has no
/// floor above zero.
const FLOORS: [Option<f64>; 6] = [
    None,
    Some(1e-12),
    Some(1e-10),
    Some(1e-9),
    Some(1e-8),
    Some(1e-7),
];

/// **XBD-1.**
#[test]
fn the_census_accounts_for_every_long_chain_firing() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    let sol = solve(&lp, &engine_opts());
    assert_eq!(sol.status, Status::Optimal, "greenbea must solve");

    assert!(
        sol.xb_resyncs > 0,
        "vacuous fixture: the long-chain guard never fired, so the census below reads nothing"
    );
    let counted: u64 = sol.xb_lc_drift_buckets.iter().sum();
    assert_eq!(
        counted, sol.xb_resyncs,
        "every long-chain firing must land in exactly one bucket — {} firings, {counted} bucketed",
        sol.xb_resyncs
    );

    // The recorded maximum must be at least the floor of the highest occupied bucket. A census that
    // reported a maximum from a bucket nothing occupies would pass the count check above.
    let highest = sol
        .xb_lc_drift_buckets
        .iter()
        .rposition(|&c| c > 0)
        .expect("at least one bucket is occupied");
    if let Some(floor) = FLOORS[highest] {
        assert!(
            sol.xb_lc_drift_max > floor,
            "max drift {:e} is below the floor {floor:e} of the highest occupied bucket {highest}",
            sol.xb_lc_drift_max
        );
    }

    // The periodic sibling is measured the same way and must be self-consistent too.
    let pp: u64 = sol.xb_pp_drift_buckets.iter().sum();
    assert_eq!(pp, sol.xb_periodic_resyncs);
}

/// **XBD-2.**
#[test]
fn a_well_conditioned_solve_records_no_significant_drift() {
    // max Σ x_j subject to Σ x_j ≤ 1 per row, all coefficients 1 — nothing to amplify.
    let mut b = ModelBuilder::new().named("WELL_CONDITIONED");
    b.sense(Sense::Maximize);
    let xs: Vec<_> = (0..40)
        .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
        .collect();
    for i in 0..30 {
        let row: Vec<_> = xs
            .iter()
            .enumerate()
            .filter(|(j, _)| (j + i) % 3 == 0)
            .map(|(_, &v)| (v, 1.0))
            .collect();
        b.add_constraint(format!("c{i}"), &row, f64::NEG_INFINITY, 1.0);
    }
    let lp = b.build().expect("valid");
    let sol = solve(&lp, &engine_opts());
    assert_eq!(sol.status, Status::Optimal);

    assert_eq!(
        sol.xb_lc_drift_buckets[5], 0,
        "a well-conditioned solve recorded a drift above 1e-7 (max {:e}) — either the fixture is \
         not well-conditioned or the census is measuring the wrong thing",
        sol.xb_lc_drift_max
    );
    assert_eq!(sol.xb_pp_drift_buckets[5], 0);
}
