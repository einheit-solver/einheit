//! **The dual form does not rebuild for the size of its terms.** On MIPLIB's `neos-1122047`
//! (57,791 rows by 5,100 columns) the small-basis child — the warm child re-solved on the model's
//! LP dual — reaches bases whose entering column `B⁻¹a_q` holds entries of `1e8` to `1e15`. The
//! primal loop's drift check read that column's FTRAN residual against an absolute `1e-7`, which
//! rounding at those magnitudes passes by itself: from the 684th pivot on, the check rebuilt the
//! factorization at the fourth update after every rebuild — 6,011 residual-triggered rebuilds in
//! 25,000 pivots, every one at a relative residual below `6e-16`, and nearly all leaving the fresh
//! factors' residual above the bar. Read relative to its terms, the residual stays at rounding
//! and the child rebuilds when its eta budget says so.
//!
//! The first child of the seed-1 dive fixes column 5,099 at one. Fetched by
//! `cargo run -p einheit --example fetch_test_instances`.

use crate::common;

use common::find_in_cache;
use einheit::lp::simplex::{PresolveMode, ReoptDualForm};
use einheit::lp::solution::ReoptForm;
use einheit::lp::{Driver, LpReopt, Options, Status, WarmStart, solve};
use einheit::model::mps::parse_mps;

/// The pivots the child is given: past the storm's onset (pivot 684) many times over.
const CHILD_PIVOTS: u64 = 10_000;

#[test]
#[ignore = "a 57,791-row MIPLIB root and 10,000 dual-form pivots — nightly --run-ignored all"]
fn the_dual_forms_first_child_on_neos_1122047_rebuilds_on_its_budget_not_its_rounding() {
    let Some(path) = find_in_cache("node-lp-work", "neos-1122047.mps") else {
        let note = "node-lp-work/neos-1122047.mps not found in the test instance cache — run \
                    `cargo run -p einheit --example fetch_test_instances` (or set \
                    EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_ALLOW_MISSING_INSTANCES").is_some(),
            "{note}"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let dual_opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let root = solve(&lp, &dual_opts);
    assert_eq!(root.status, Status::Optimal, "the root");

    // the dual form alone, capped well past where the storm began.
    let child_opts = Options {
        reopt_dual_form: ReoptDualForm::On,
        max_iters: CHILD_PIVOTS,
        ..dual_opts.clone()
    };
    let mut handle = LpReopt::new();
    handle.set_root_pivots(root.iters);
    if let Some(w) = &root.dse_weights {
        handle.set_root_edge_weights(w, &root.basic_vars, lp.num_cols() + lp.num_rows());
    }
    let bounds = vec![(5099usize, 1.0, 1.0)];
    let warm = WarmStart {
        basis: &root.var_status,
        bound_changes: &bounds,
    };
    let child = handle.reoptimize(&lp, &warm, &child_opts);
    assert_eq!(
        child.reopt_form,
        Some(ReoptForm::Dual),
        "the child must run on the dual form for this gate to read it"
    );
    // non-vacuity: the storm began at the 684th pivot; a child that stopped before a few
    // thousand pivots never reached the bases it read.
    assert!(
        child.iters >= 2_000,
        "the dual-form child stopped at {} pivots ({:?}) — before the bases the gate is about",
        child.iters,
        child.status
    );
    // what the child read, for a `--no-capture` run to record.
    eprintln!(
        "the dual-form child: {} pivots, {} drift rebuilds, {} rebuilds in all",
        child.iters, child.residual_refactorizes, child.refactorizes
    );
    // the storm rebuilt at every fourth pivot; one drift rebuild in a hundred pivots is far
    // outside it and well above what the check reads at rounding (14 in 10,000 measured).
    assert!(
        child.residual_refactorizes * 100 <= child.iters,
        "the dual-form child rebuilt {} times on the drift check in {} pivots ({} rebuilds in \
         all): the check is reading its own rounding again",
        child.residual_refactorizes,
        child.iters,
        child.refactorizes
    );
}
