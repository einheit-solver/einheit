//! **The warm path runs the carry's ratio test** — the dual warm start (`reoptimize`) resolves
//! the same `DualRatioTest` monomorphization a cold `solve` does under the same `Options`.
//!
//! ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen))
//! promoted the movability screen into the carry: `Options::default()` erases the dual ratio
//! seat to `DualBfrtScreenedRatio`. The cold erase boundary and the warm one are two match
//! tables over the same runtime selectors, and nothing in the type system forces them to agree —
//! the warm table once matched on `bound_flip` alone and every BFRT arm named the unscreened
//! `DualBfrtRatio`, so every branch-and-bound child solve ran the pre-promotion ratio test while
//! the root ran the carry's. This gate pins the two tables to one resolution.
//!
//! Both arms read `Solution::composition`, which is the executed monomorphization's type name
//! (not a table describing it), so the assertion is on what actually ran.
//!
//! The mechanism is pinned on an inline LP rather than a fetched instance: identity is decided
//! at the erase boundary before the first pivot, so any model that reaches the dual driver
//! exercises it.

use einheit_lp::{Lp, LpBuilder, Options, Sense, Status, WarmStart, reoptimize, solve};

/// max 5x + 4y  s.t.  6x + 4y <= 24,  x + 2y <= 6,  x, y in [0, 10] — LP optimum (3, 1.5),
/// so `y` is fractional and the floor child `y <= 1` is a genuine warm re-solve.
fn branching_lp() -> Lp {
    let mut b = LpBuilder::new().named("REOPT_SCREEN_GATE");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 10.0);
    let y = b.add_var("y", 4.0, 0.0, 10.0);
    b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
    b.build().expect("branching model is valid")
}

/// Solve the root cold, warm-start the `y <= 1` child from its basis, and return the two
/// executed compositions `(cold, warm)` — the cold arm re-solved on the child's bounds so the two
/// solves are of the same model.
fn cold_and_warm_compositions(opts: &Options) -> (&'static str, &'static str) {
    let lp = branching_lp();
    let root = solve(&lp, opts);
    assert_eq!(root.status, Status::Optimal);
    assert!(
        (root.x[1] - 1.5).abs() < 1e-9,
        "y is fractional at the root"
    );

    let child_bounds = [(1usize, 0.0, 1.0)];
    let warm = reoptimize(
        &lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &child_bounds,
        },
        opts,
    );
    assert_eq!(warm.status, Status::Optimal);

    let mut child = lp.clone();
    child.col_upper[1] = 1.0;
    let cold = solve(&child, opts);
    assert_eq!(cold.status, Status::Optimal);
    assert!(
        (warm.objective - cold.objective).abs() < 1e-9,
        "warm {} != cold {}",
        warm.objective,
        cold.objective
    );
    (cold.composition, warm.composition)
}

/// **The pin.** Under `Options::default()` the warm path runs the carry's screened ratio test —
/// the same composition the cold solve reports.
#[test]
fn warm_start_runs_the_carry_ratio_test_under_default_options() {
    let (cold, warm) = cold_and_warm_compositions(&Options::default());
    assert!(
        cold.contains("DualBfrtScreenedRatio"),
        "the cold carry is the screened BFRT: {cold}"
    );
    assert!(
        warm.contains("DualBfrtScreenedRatio"),
        "the warm path must run the carry's screened ratio test, ran: {warm}"
    );
    assert_eq!(
        warm, cold,
        "the warm and cold erase boundaries resolved different compositions"
    );
}

/// **The non-vacuity arm.** Switching the screen off (`dual_simplex.ratio_test.movability_screen = "off"`) must still
/// steer the warm path to the unscreened `DualBfrtRatio` — and the two boundaries must still
/// agree — so the pin above can only be green because the selector really is read on the warm
/// path, not because the reporter returns a constant.
#[test]
fn warm_start_honours_the_screen_switch() {
    let mut opts = Options::default();
    opts.dual.ratio.movability_screen = false;
    let (cold, warm) = cold_and_warm_compositions(&opts);
    assert!(
        warm.contains("DualBfrtRatio") && !warm.contains("DualBfrtScreenedRatio"),
        "screen off must select the unscreened BFRT on the warm path, ran: {warm}"
    );
    assert_eq!(warm, cold);
}

/// The textbook arm — `bound_flip = false` is the third value of the ratio axis, and the screen
/// flag is inert under it on both paths.
#[test]
fn warm_start_resolves_textbook_when_bound_flip_is_off() {
    let mut opts = Options::default();
    opts.dual.ratio.bound_flip = false;
    let (cold, warm) = cold_and_warm_compositions(&opts);
    assert!(
        warm.contains("DualTextbookRatio"),
        "bound_flip off must select the textbook ratio test on the warm path, ran: {warm}"
    );
    assert_eq!(warm, cold);
}
