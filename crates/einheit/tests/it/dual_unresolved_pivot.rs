//! **A warm dual that took a pivot below the resolution of its entering column.**
//!
//! The fixture is one round of a cut loop at a node of a sub-MIP: a knapsack model of 14 columns
//! with its objective cutoff and eight cut rows, the basis the round's re-solve started from and
//! the node's bound changes. It is infeasible, and a cold solve proves that in five pivots.
//!
//! From its basis the dual's third pivot is the cutoff row, whose one eligible entry is `1.9e-7`
//! beside entries of `10`. The basis is nearly singular after it. The next row has no entering
//! column; the dual refactorizes before it trusts that, and on the fresh factors four entries of
//! `1e-8` that changed sign across the refactorize are eligible. The one the ratio test picked
//! was `1.0e-8` by its row and `1.1e-8` by its column, whose largest entry is `2.8e8`: a pivot
//! element sixteen digits below its column, where the solve that formed the column resolves
//! none. A debug build stopped there on the alpha seam assertion. A release build took the
//! pivot, the next factorization was singular, and the solve ended as a numerical failure. Such
//! a pivot is now refused, the row reports no entering column, and the verified ray declares the
//! round infeasible.

#![cfg(feature = "mip")]

use einheit::lp::simplex::ReoptDualForm;
use einheit::lp::solution::BasisStatus;
use einheit::lp::{
    LpReopt, Options, PresolveMode, Status, StopReason, WarmStart, reoptimize, solve,
};
use einheit::mip;
use einheit::model::Model;
use einheit::model::mps::parse_mps;

use crate::common::fixture;

/// The round's relaxation, the basis its re-solve started from, and the node's bound changes.
fn round() -> (Model, Vec<BasisStatus>, Vec<(usize, f64, f64)>) {
    captured("cut-round-cutoff-infeasible")
}

/// A captured re-solve: the relaxation `<stem>.mps`, its starting basis and its bound changes.
fn captured(stem: &str) -> (Model, Vec<BasisStatus>, Vec<(usize, f64, f64)>) {
    let lp = parse_mps(&fixture(&format!("{stem}.mps"))).expect("parse");
    let basis: Vec<BasisStatus> = fixture(&format!("{stem}.basis"))
        .trim()
        .bytes()
        .map(|b| match b {
            b'B' => BasisStatus::Basic,
            b'L' => BasisStatus::NonbasicLower,
            b'U' => BasisStatus::NonbasicUpper,
            other => panic!("unexpected basis letter {}", other as char),
        })
        .collect();
    assert_eq!(basis.len(), lp.num_cols() + lp.num_rows());
    let bounds = fixture(&format!("{stem}.bounds"))
        .lines()
        .map(|line| {
            let mut fields = line.split_whitespace();
            let mut next = || fields.next().expect("three fields a line");
            (
                next().parse().expect("a column"),
                next().parse().expect("a lower bound"),
                next().parse().expect("an upper bound"),
            )
        })
        .collect();
    (lp, basis, bounds)
}

/// The node LP options of the search.
fn node_opts() -> Options {
    Options {
        presolve: PresolveMode::Off,
        reopt_dual_form: ReoptDualForm::Off,
        ..mip::Options::default().lp.clone()
    }
}

#[test]
fn the_warm_dual_refuses_a_pivot_below_its_columns_resolution() {
    let (lp, basis, bounds) = round();
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &bounds,
    };
    let stateless = reoptimize(&lp, &warm, &node_opts());
    let on_handle = LpReopt::new().reoptimize(&lp, &warm, &node_opts());
    for (sol, what) in [(&stateless, "stateless"), (&on_handle, "on a fresh handle")] {
        assert_eq!(
            (sol.status, sol.stop_reason),
            (Status::Infeasible, StopReason::Concluded),
            "the warm start {what} ended {:?} after {} pivots and {} repairs",
            sol.stop_reason,
            sol.iters,
            sol.singular_repairs
        );
        assert!(
            sol.dual_unresolved_pivot_rejects >= 1,
            "{what}: no pivot was refused, so the round no longer reads the rule"
        );
        assert_eq!(sol.singular_repairs, 0, "{what}");
        assert!(sol.iters < 20, "{what}: {} pivots", sol.iters);
    }
}

/// Without the refusal the pivot is taken: a debug build stops on the seam assertion.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "seam contract violated")]
fn without_the_refusal_the_pivot_reaches_the_update() {
    let (lp, basis, bounds) = round();
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &bounds,
    };
    let mut opts = node_opts();
    opts.dual.ratio.unresolved_pivot = false;
    let _ = reoptimize(&lp, &warm, &opts);
}

/// Without the refusal a release build takes the pivot. The next pivot's cross-check then
/// rebuilds the factorization, the rebuild is singular and repaired, and the choice the loop had
/// made on the old basis is gone: its entry in the re-solved column was `3e-15`. The loop used to
/// pivot on it anyway and end on a singular basis; it now drops the choice, chooses again on the
/// repaired basis and proves the round infeasible.
#[test]
#[cfg(not(debug_assertions))]
fn without_the_refusal_a_choice_the_repair_outdated_is_made_again() {
    let (lp, basis, bounds) = round();
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &bounds,
    };
    let mut opts = node_opts();
    opts.dual.ratio.unresolved_pivot = false;
    let sol = reoptimize(&lp, &warm, &opts);
    assert_eq!(
        (sol.status, sol.stop_reason),
        (Status::Infeasible, StopReason::Concluded),
        "after {} pivots and {} repairs",
        sol.iters,
        sol.singular_repairs
    );
    assert_eq!(sol.dual_unresolved_pivot_rejects, 0, "the refusal is off");
    assert!(
        sol.singular_repairs >= 1,
        "the cross-check's rebuild must repair"
    );
    assert!(
        sol.dual_choices_dropped_after_repair >= 1,
        "the loop must have dropped the choice the repair outdated"
    );
}

#[test]
fn the_round_is_infeasible_from_a_cold_start() {
    let (mut lp, _, bounds) = round();
    for (j, lower, upper) in bounds {
        lp.col_lower[j] = lower;
        lp.col_upper[j] = upper;
    }
    for opts in [
        Options::default(),
        Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    ] {
        let sol = solve(&lp, &opts);
        assert_eq!(
            sol.status,
            Status::Infeasible,
            "presolve {:?}",
            opts.presolve
        );
    }
}

/// **A pivot that clears the absolute bar only because its row is large.** The second fixture is
/// a node LP of a mutation sub-MIP (16 columns, 42 rows), with its starting basis and the node's
/// bound changes. Its warm dual takes a genuine pivot of `9e-7` on its seventh step, which leaves
/// the basis nearly singular; three pivots later, on fresh factors, the ratio test picks an
/// element of `1.3e-6` by its row, whose largest entry is about 10, and `5.7e-6`, of the
/// opposite sign, by its entering column, whose largest entry is `1.1e9`. Read against its row
/// the pivot is small, its column is read, and it is refused as below the column's resolution.
fn node() -> (Model, Vec<BasisStatus>, Vec<(usize, f64, f64)>) {
    captured("node-dual-pivot-sign")
}

#[test]
fn the_warm_dual_reads_a_pivot_against_its_rows_scale() {
    let (lp, basis, bounds) = node();
    let warm = WarmStart {
        basis: &basis,
        bound_changes: &bounds,
    };
    let stateless = reoptimize(&lp, &warm, &node_opts());
    let on_handle = LpReopt::new().reoptimize(&lp, &warm, &node_opts());
    for (sol, what) in [(&stateless, "stateless"), (&on_handle, "on a fresh handle")] {
        assert_eq!(
            (sol.status, sol.stop_reason),
            (Status::Infeasible, StopReason::Concluded),
            "the warm start {what} ended {:?} after {} pivots and {} repairs",
            sol.stop_reason,
            sol.iters,
            sol.singular_repairs
        );
        assert!(
            sol.dual_unresolved_pivot_rejects >= 1,
            "{what}: no pivot was refused, so the node no longer reads the rule"
        );
        assert_eq!(sol.singular_repairs, 0, "{what}");
    }
}

#[test]
fn the_node_is_infeasible_from_a_cold_start() {
    let (mut lp, _, bounds) = node();
    for (j, lower, upper) in bounds {
        lp.col_lower[j] = lower;
        lp.col_upper[j] = upper;
    }
    for opts in [
        Options::default(),
        Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    ] {
        let sol = solve(&lp, &opts);
        assert_eq!(
            sol.status,
            Status::Infeasible,
            "presolve {:?}",
            opts.presolve
        );
    }
}
