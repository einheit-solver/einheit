//! **The warm path runs the carry's ratio test** — the dual warm start (`reoptimize`) resolves
//! the same dual ratio test a cold `solve` does under the same `Options`.
//!
//! ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen))
//! promoted the movability screen into the carry: `Options::default()` resolves the dual ratio
//! strategy to `DualBfrtScreenedRatio`. The warm entry once resolved the strategy through its own table,
//! which matched on `bound_flip` alone and named the unscreened `DualBfrtRatio`, so every
//! branch-and-bound child solve ran the pre-promotion ratio test while the root ran the carry's.
//! Both entries now resolve through one function; this gate pins that they agree.
//!
//! Both arms read `Solution::composition`, which names the components that executed (not a table
//! describing them), so the assertion is on what actually ran.
//!
//! The mechanism is pinned on an inline LP rather than a fetched instance: identity is decided
//! when the solve resolves its components, before the first pivot, so any model that reaches the dual driver
//! exercises it.

use einheit::lp::{Model, Options, Sense, Status, WarmStart, reoptimize, solve};
use einheit::model::ModelBuilder;

/// max 5x + 4y  s.t.  6x + 4y <= 24,  x + 2y <= 6,  x, y in [0, 10] — LP optimum (3, 1.5),
/// so `y` is fractional and the floor child `y <= 1` is a genuine warm re-solve.
fn branching_lp() -> Model {
    let mut b = ModelBuilder::new().named("REOPT_SCREEN_GATE");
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
fn cold_and_warm_compositions(opts: &Options) -> (String, String) {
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

/// **The pin.** With the screen on (the carry since ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen))) the warm path runs the screened
/// ratio test — the same composition the cold solve reports. The screen is set explicitly so the
/// arm keeps its meaning across a default flip.
#[test]
fn warm_start_runs_the_screened_ratio_test_when_the_screen_is_on() {
    let mut opts = Options::default();
    opts.dual.ratio.bound_flip = true;
    opts.dual.ratio.movability_screen = true;
    let (cold, warm) = cold_and_warm_compositions(&opts);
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
        "the warm and cold entries resolved different compositions"
    );
}

/// **The non-vacuity arm.** Switching the screen off (`lp.simplex.method.dual.ratio_test.movability_screen = "off"`) must still
/// steer the warm path to the unscreened `DualBfrtRatio` — and the two entries must still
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
