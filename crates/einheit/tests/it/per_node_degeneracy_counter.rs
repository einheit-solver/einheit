//! **A warm child's `degenerate_dual_pivots` counts that child, not the dive.**
//!
//! `Solution::degenerate_dual_pivots` (feature `stats`) is the zero-dual-step pivot count — the
//! observable every warm-node degeneracy argument is reasoned from. On a dive it is read per
//! child, and the whole reading depends on one property that nothing else pins: **each re-solve
//! reports its own count**, not a running total carried across the persistent handle.
//!
//! Why that needs a gate rather than a comment. A cumulative counter is not a loud failure — it
//! returns a well-formed number for every node, monotonically rising, which reads perfectly like
//! "the dive gets more degenerate as it deepens". The wrong reading is indistinguishable from the
//! right one at the point of use, and it is only caught by asking a question the number cannot
//! answer honestly: *can a child report more degenerate pivots than it took pivots?*
//!
//! That is exactly how the root's counter was caught misreading on 2026-09-13 — a census keyed to
//! it produced shares of 191.4% and 2356.5%, values that cannot be true, which is what exposed
//! that `stats.degenerate_dual_pivots` is the COLD ROOT's and is unchanged by `--dive`.
//!
//! * **PND-1** ([`every_warm_child_counts_only_its_own_degenerate_pivots`]): on `degen3` the root
//!   makes many zero-dual-step pivots and the warm children are short. Every child's count is
//!   bounded by its own iteration count — which a total accumulated across the handle cannot
//!   satisfy, because the root's count alone already exceeds a child's pivots.
//! * **PND-2** ([`the_root_of_that_solve_is_actually_degenerate`]): the complement. Without it
//!   PND-1 passes vacuously on a model that makes no degenerate pivots at all, where `0 <= iters`
//!   holds for any implementation.

#![cfg(feature = "stats")]

use crate::common;

use common::fixture;
use einheit::lp::simplex::PresolveMode;
use einheit::lp::{Driver, LpReopt, Model, Options, Status, WarmStart, solve};
use einheit::model::mps::parse_mps;

/// Presolve off: the warm path never presolves, so the root must not either — otherwise the
/// parent basis is stated in a different model's space than the children are re-solved in.
fn engine_opts() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

fn degen3() -> Model {
    parse_mps(&fixture("degen3.mps")).expect("parse degen3")
}

/// Three nodes, each pinning one structural column to the value the root gave it (rounded), so a
/// child is a genuine re-solve under tightened bounds and still short.
fn nodes(lp: &Model, x: &[f64]) -> Vec<Vec<(usize, f64, f64)>> {
    let mut out = Vec::new();
    let mut taken = Vec::new();
    for j in 0..lp.num_cols() {
        if taken.len() == 3 {
            break;
        }
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        let v = x[j];
        // A column with room to be pinned strictly inside its box: pinning one already at a bound
        // changes nothing and the child would be a no-op re-solve.
        if v > lo + 1e-6 && v < hi - 1e-6 && v.is_finite() {
            taken.push((j, v, v));
            out.push(taken.clone());
        }
    }
    out
}

#[test]
fn the_root_of_that_solve_is_actually_degenerate() {
    let lp = degen3();
    let root = solve(&lp, &engine_opts());
    assert_eq!(root.status, Status::Optimal, "degen3 root must solve");
    assert!(
        root.degenerate_dual_pivots > 0,
        "degen3's root makes no zero-dual-step pivots ({} of {} iters) — PND-1's bound would then \
         hold for any implementation, cumulative or not, and prove nothing",
        root.degenerate_dual_pivots,
        root.iters
    );
}

#[test]
fn every_warm_child_counts_only_its_own_degenerate_pivots() {
    let lp = degen3();
    let opts = engine_opts();
    let root = solve(&lp, &opts);
    assert_eq!(root.status, Status::Optimal, "degen3 root must solve");

    let node_list = nodes(&lp, &root.x);
    assert!(
        node_list.len() == 3,
        "expected three pinnable columns, found {}",
        node_list.len()
    );

    let mut handle = LpReopt::new();
    let mut basis = root.var_status.clone();
    let mut checked = 0usize;
    for (depth, changes) in node_list.iter().enumerate() {
        let sol = handle.reoptimize(
            &lp,
            &WarmStart {
                basis: &basis,
                bound_changes: changes,
            },
            &opts,
        );
        if sol.status != Status::Optimal {
            break; // an infeasible node is a legitimate dive outcome; it counts nothing
        }
        assert!(
            sol.degenerate_dual_pivots <= sol.iters,
            "child at depth {depth} reports {} degenerate pivots in {} iterations — a count \
             accumulated across the handle rather than this child's own",
            sol.degenerate_dual_pivots,
            sol.iters
        );
        // The assertion above only bites when a running total would actually overflow this
        // child's pivots. Record that it does for at least one child, or the gate is decorative.
        if sol.iters < root.degenerate_dual_pivots {
            checked += 1;
        }
        basis = sol.var_status.clone();
    }
    assert!(
        checked > 0,
        "no child was shorter than the root's {} degenerate pivots, so the bound could not have \
         caught a cumulative counter on this model — the gate would pass either way",
        root.degenerate_dual_pivots
    );
}
