//! **The final audit's rounding-error floor** — a row activity is judged at the engine tolerance
//! plus the rounding error of the sum that produced it, never below it.
//!
//! `finish` audits every `Optimal` point against the whole model: each row activity `Σ a_ij x_j`
//! against the row's box at `feasibility_tol · (1 + scale)`. On a row of large *cancelling*
//! terms that bar sits below what double precision can resolve: leo1's row `R0000001` sums 72
//! terms of magnitude up to 3.9e8 to an equality at 0, one ulp of its largest term is 6e-8, and
//! the returned activity of 1.6e-7 — two to three ulps — failed a 1e-7 bar. The refinement that
//! precedes the audit computes the same sum and cannot see it either. So every warm re-solve on
//! the handle (which runs unscaled) and the unscaled cold solve declared `InfeasiblePoint` after
//! zero pivots on a node the field solves, while the scaled cold path passed the same vertex only
//! because it audits in scaled space. The floor is Higham's `γ_k Σ|a_ij x_j|` for a `k`-term sum:
//! per row, bounded by the row's own terms, zero on a row of small terms — a real violation stays
//! one.
//!
//! * **ARF-1** ([`a_cancelling_row_of_large_terms_is_optimal_unscaled_and_warm`]): the mechanism
//!   on a three-row system whose first row cancels terms of order 1e10 to 0. The unscaled cold
//!   solve, the stateless warm re-solve on the scaled root's basis, and the persistent handle all
//!   read `Optimal` at the exact optimum; and the fixture is shown to exercise the floor — at
//!   least one returned point carries a naive row residual above the bare tolerance.
//! * **ARF-2** ([`leo1_warm_resolve_on_the_root_basis_is_optimal`]): the instance — leo1's root
//!   relaxation from the public MIPLIB file (the yardstick's seed-0 chain, node 1 fixes column
//!   `C0001507` to 0 where the root already has it at 0, nonbasic at lower). The handle's
//!   re-solve, the no-change re-solve and the unscaled cold solve all read `Optimal` at the
//!   root's objective.

use crate::common;

use common::{assert_close_rel, find_in_cache};
use einheit::lp::simplex::PresolveMode;
use einheit::lp::{
    Driver, LpReopt, Model, Options, Sense, Status, StopReason, WarmStart, reoptimize, solve,
};
use einheit::model::ModelBuilder;
use einheit::model::mps::parse_mps;

fn dual_opts() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

fn unscaled(opts: &Options) -> Options {
    Options {
        scale: false,
        ..opts.clone()
    }
}

/// `min x + y + z` over the square system
///
/// ```text
/// 0.3 x + 0.7 y − 1.1 z = 0        (the cancelling row)
/// 1.3 x + 0.9 y + 0.2 z = rhs1
/// 0.5 x − 0.4 y + 0.6 z = rhs2
/// ```
///
/// with `x, y, z ≥ 0`. The point is unique; for the rhs pairs below it is positive with entries
/// of order 1e10, so the first row's three terms are of order 1e9–1e10 and cancel to 0 — their
/// ulps sit at 1e-6, forty times the engine tolerance.
fn cancelling_row_lp(rhs1: f64, rhs2: f64) -> Model {
    let mut b = ModelBuilder::new().named("CANCELLING_ROW");
    b.sense(Sense::Minimize);
    let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
    let y = b.add_var("y", 1.0, 0.0, f64::INFINITY);
    let z = b.add_var("z", 1.0, 0.0, f64::INFINITY);
    b.add_constraint("cancel", &[(x, 0.3), (y, 0.7), (z, -1.1)], 0.0, 0.0);
    b.add_constraint("r1", &[(x, 1.3), (y, 0.9), (z, 0.2)], rhs1, rhs1);
    b.add_constraint("r2", &[(x, 0.5), (y, -0.4), (z, 0.6)], rhs2, rhs2);
    b.build().expect("valid")
}

/// The fixtures with their exact optima (`x + y + z`, computed in rational arithmetic).
const FIXTURES: &[(f64, f64, f64)] = &[
    (3.7e10 + 0.1, 1.1e10 + 0.3, 43_938_223_937.994_85),
    (2.9e10 + 0.7, 7e9 + 0.1, 36_525_096_526.066_925),
    (5.3e10 + 0.3, 1.7e10 + 0.9, 61_338_481_337.794_08),
    (4.1e10 + 0.9, 1.3e10 + 0.7, 47_644_787_645.299_87),
];

/// The cancelling row's activity summed the way the audit sums it (column order, naive).
fn cancelling_row_activity(x: &[f64]) -> f64 {
    0.3 * x[0] + 0.7 * x[1] + (-1.1) * x[2]
}

/// **ARF-1.**
#[test]
fn a_cancelling_row_of_large_terms_is_optimal_unscaled_and_warm() {
    let opts = dual_opts();
    let mut worst_naive_residual = 0.0f64;
    for &(rhs1, rhs2, optimum) in FIXTURES {
        let lp = cancelling_row_lp(rhs1, rhs2);
        let root = solve(&lp, &opts);
        assert_eq!(
            root.status,
            Status::Optimal,
            "scaled cold solve, rhs {rhs1}"
        );
        assert_close_rel(root.objective, optimum, 1e-12, "scaled cold objective");

        // the unscaled cold path audits in model space — the space the floor is needed in.
        let cold = solve(&lp, &unscaled(&opts));
        assert_eq!(
            (cold.status, cold.stop_reason),
            (Status::Optimal, StopReason::Concluded),
            "unscaled cold solve, rhs {rhs1}: a cancelling row of large terms must not fail the \
             audit for a residual below its rounding floor"
        );
        assert_close_rel(cold.objective, optimum, 1e-12, "unscaled cold objective");
        worst_naive_residual = worst_naive_residual.max(cancelling_row_activity(&cold.x).abs());

        // the stateless warm re-solve on the scaled root's basis, no bound change — the leo1
        // shape: the parent's vertex re-audited unscaled after zero pivots.
        let warm = WarmStart {
            basis: &root.var_status,
            bound_changes: &[],
        };
        let re = reoptimize(&lp, &warm, &opts);
        assert_eq!(
            (re.status, re.stop_reason),
            (Status::Optimal, StopReason::Concluded),
            "stateless warm re-solve, rhs {rhs1}"
        );
        assert_close_rel(re.objective, optimum, 1e-12, "warm objective");
        worst_naive_residual = worst_naive_residual.max(cancelling_row_activity(&re.x).abs());

        // and the persistent handle, twice: a fresh restore, then the plunge fast path.
        let mut handle = LpReopt::new();
        for call in 0..2 {
            let h = handle.reoptimize(&lp, &warm, &opts);
            assert_eq!(
                (h.status, h.stop_reason),
                (Status::Optimal, StopReason::Concluded),
                "handle call {call}, rhs {rhs1}"
            );
            assert_close_rel(h.objective, optimum, 1e-12, "handle objective");
            worst_naive_residual = worst_naive_residual.max(cancelling_row_activity(&h.x).abs());
        }
    }
    // Non-vacuity: the fixtures exercise the floor — at least one returned point's cancelling
    // row reads above the bare engine tolerance (1e-7 at a bound of 0), i.e. the audit without
    // the floor would have failed it. If every point ever reads exact here, the arm above proves
    // nothing about the floor; move the magnitudes up.
    assert!(
        worst_naive_residual > 1e-7,
        "no fixture produced a residual above the bare tolerance (worst {worst_naive_residual:e}) \
         — the fixtures no longer exercise the rounding floor"
    );
    // ... and stays inside it: the floor admits rounding, not a violation. Three terms of order
    // 1e10: γ_3 · Σ|t| ≈ 3 · 1.1e-16 · 3e10 ≈ 1e-5.
    assert!(
        worst_naive_residual < 1e-5,
        "worst residual {worst_naive_residual:e} is above the rounding floor of the fixture"
    );
}

/// **ARF-2.** leo1's root relaxation, the yardstick's seed-0 chain: node 1 fixes `C0001507`
/// (column 1506) to 0. Objective 388 573 315.509 607 6 at the root and at the node. Cheap and
/// deterministic (a sub-second solve), so the instance is pinned beside the mechanism.
#[test]
fn leo1_warm_resolve_on_the_root_basis_is_optimal() {
    let Some(path) = find_in_cache("node-lp-work", "leo1_root.mps") else {
        // Absent from the cache it is skipped with a note — or fails, under
        // `EINHEIT_GATE_REQUIRE_INSTANCES`, the arm the certification tier runs with.
        let note = "node-lp-work/leo1_root.mps not found in the test instance cache — run `cargo \
                    run -p einheit --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let opts = dual_opts();
    const ROOT_OBJECTIVE: f64 = 388_573_315.509_607_6;

    let root = solve(&lp, &opts);
    assert_eq!(root.status, Status::Optimal, "leo1 root, scaled cold solve");
    assert_close_rel(root.objective, ROOT_OBJECTIVE, 1e-9, "leo1 root objective");

    // the branching step of the yardstick's seed-0 chain, node 1.
    let col = common::col_index(&lp, "C0001507");
    assert_eq!(col, 1506);
    assert_eq!(
        root.x[col], 0.0,
        "the fixed column is already at 0 at the root"
    );

    let mut handle = LpReopt::new();
    let node = WarmStart {
        basis: &root.var_status,
        bound_changes: &[(col, 0.0, 0.0)],
    };
    let child = handle.reoptimize(&lp, &node, &opts);
    assert_eq!(
        (child.status, child.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "leo1 node 1 on the handle: {} pivots",
        child.iters
    );
    assert_close_rel(
        child.objective,
        ROOT_OBJECTIVE,
        1e-9,
        "leo1 node 1 objective",
    );

    // no bound change at all: the root's own vertex, re-audited unscaled.
    let same = WarmStart {
        basis: &root.var_status,
        bound_changes: &[],
    };
    let again = reoptimize(&lp, &same, &opts);
    assert_eq!(
        (again.status, again.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "leo1 no-change warm re-solve"
    );
    assert_close_rel(
        again.objective,
        ROOT_OBJECTIVE,
        1e-9,
        "leo1 no-change objective",
    );

    // and the unscaled cold solve, which audits the same row in the same space.
    let cold = solve(&lp, &unscaled(&opts));
    assert_eq!(
        (cold.status, cold.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "leo1 unscaled cold solve"
    );
    assert_close_rel(
        cold.objective,
        ROOT_OBJECTIVE,
        1e-9,
        "leo1 unscaled cold objective",
    );
}
