//! **The implied-bound width bar — correctness gate.** The lever
//! ([`DefaultPresolve::implied_width_bar`] / `lp.simplex.presolve.implied.width_bar = W`) suppresses
//! **materializing** a propagation-derived implied bound that would turn a previously infinite
//! column side finite while leaving a box wider than `W`. Such a bound is redundant for the solver
//! (it is implied by the rows) but turns a one-sided column into a boxed one, and the BoundFlip
//! phase-1 handoff then seats it at whichever bound the dual demands — on greenbea the shipped
//! presolve manufactures 3339 boxed columns (raw: 290) injecting ~10× HiGHS's phase-2 entry load
//! (the persistence probe). Suppressing at derivation time keeps every downstream reduction
//! consistent by construction. Two-arm gate:
//!
//! * **Same-optimum** — a suppressed implied bound is redundant by derivation, so the reduced model
//!   solves to the identical optimum (fast fixture + the `#[ignore]` greenbea arm vs its published
//!   optimum).
//! * **Non-vacuity** — on a fixture where propagation materializes a wide box, the reduced model's
//!   column bound is **finite without** the bar and **infinite with** it (asserted directly on the
//!   emitted `Model`), and the boxed-column census drops on real greenbea.

use einheit::lp::presolve::{DefaultPresolve, ImpliedLayer, PresolveStatus, Presolver};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::{Model, Sense};

use crate::common;
use common::fixture;
use einheit::model::mps::parse_mps;

const INF: f64 = f64::INFINITY;
const OPT_TOL: f64 = 1e-6;

/// Dense rows → CSC `Model` (the same local helper shape as the sibling presolve gates).
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Model {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Model {
        name: "implied-width-bar-gate".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_bounds.iter().map(|b| b.0).collect(),
        col_upper: col_bounds.iter().map(|b| b.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// A fixture whose bound propagation materializes a WIDE box: `x ∈ [0, ∞)` with
/// `x + y ≤ 1e7` (`y ∈ [0, 5]`) implies `x ≤ 1e7` — a 1e7-wide box on a previously one-sided
/// column, far above any sensible bar. A second genuinely-binding row keeps the model from
/// collapsing. Optimum 1 at `x = 1, y = 0, z = 0`.
fn wide_box_lp() -> Model {
    build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0],
        &[(0.0, INF), (0.0, 5.0), (0.0, INF)],
        &[
            (vec![1.0, 1.0, 0.0], -INF, 1e7), // x + y <= 1e7 → implies x <= 1e7 (the wide box)
            (vec![1.0, 0.0, 1.0], 1.0, INF),  // x + z >= 1 (keeps the optimum off zero)
        ],
    )
}

/// The reduced model an arm produces.
fn reduced(p: &DefaultPresolve, lp: &Model) -> Model {
    let res = p.presolve(lp);
    assert_eq!(res.status, PresolveStatus::Reduced, "fixture must reduce");
    res.model
}

/// Solve through a presolver (solver presolve OFF), original-space objective.
fn optimum_via(p: &DefaultPresolve, lp: &Model) -> f64 {
    let model = reduced(p, lp);
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(&model, &opts);
    assert_eq!(sol.status, Status::Optimal, "reduced model must be Optimal");
    sol.objective
}

/// The count of boxed columns (both bounds finite) in a reduced model — the injection lever's
/// public structural observable.
fn boxed_columns(model: &Model) -> usize {
    (0..model.num_cols())
        .filter(|&j| model.col_lower[j].is_finite() && model.col_upper[j].is_finite())
        .count()
}

/// **Non-vacuity + same-optimum on the wide-box fixture.** Without the bar the reduced model
/// carries the materialized finite bound (the carry arm proves the fixture genuinely
/// materializes); with the bar the column stays one-sided. Both arms land the optimum 1.
#[test]
fn bar_suppresses_a_wide_materialized_bound_and_stays_same_optimum() {
    let lp = wide_box_lp();
    // ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) ships the implied layer in `Admit`, under which the aggregator substitutes this
    // fixture's implied-free column away entirely — the bar (subsumed by the layer) is a
    // pre-layer mechanism, so both arms pin `Off` to keep the column it inspects in the model.
    // Likewise the dominated-column rule — ADR 0071 (the dominated-column rule is the shipped presolve default) — fixes this fixture's inspected column
    // outright, so both arms pin it off too.
    let carry = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .dominated_cols(false);
    let barred = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .dominated_cols(false)
        .implied_width_bar(Some(1e4));

    let carry_model = reduced(&carry, &lp);
    let barred_model = reduced(&barred, &lp);

    // x is column 0 in both reduced models (nothing removes it in this fixture).
    assert!(
        carry_model.col_upper[0].is_finite(),
        "carry arm must materialize the implied x <= 1e7 (fixture non-vacuity), got {}",
        carry_model.col_upper[0]
    );
    assert!(
        barred_model.col_upper[0].is_infinite(),
        "the bar must suppress the wide materialization, got {}",
        barred_model.col_upper[0]
    );
    assert!(
        boxed_columns(&barred_model) < boxed_columns(&carry_model),
        "boxed-column census must drop under the bar"
    );

    let carry_opt = optimum_via(&carry, &lp);
    let barred_opt = optimum_via(&barred, &lp);
    assert!(
        (carry_opt - 1.0).abs() < OPT_TOL,
        "carry optimum {carry_opt} != 1"
    );
    assert!(
        (barred_opt - 1.0).abs() < OPT_TOL,
        "barred optimum {barred_opt} != 1"
    );
}

/// **A NARROW materialization survives the bar** — the bar must only suppress wide boxes, not
/// disable propagation: with `x + y ≤ 8` the implied `x ≤ 8` (width 8 < bar 1e4) materializes in
/// both arms identically. Both arms pin the implied layer `Off`, as the wide-box arm does: under
/// the shipped `Admit` layer the bar is ignored by design, and the two arms would be one
/// configuration twice.
#[test]
fn narrow_materialization_survives_the_bar() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0],
        &[(0.0, INF), (0.0, 5.0), (0.0, INF)],
        &[
            (vec![1.0, 1.0, 0.0], -INF, 8.0),
            (vec![1.0, 0.0, 1.0], 1.0, INF),
        ],
    );
    // The dominated-column rule would fix the inspected column; both arms pin it off (see above).
    let carry = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .dominated_cols(false);
    let barred = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .dominated_cols(false)
        .implied_width_bar(Some(1e4));
    // Non-vacuity: the barred arm's configuration does suppress a wide bound, so the equality
    // below is the bar choosing to keep a narrow one, not a bar that never engages.
    assert!(
        reduced(&barred, &wide_box_lp()).col_upper[0].is_infinite(),
        "the barred configuration must suppress the wide fixture's bound"
    );
    let carry_model = reduced(&carry, &lp);
    let barred_model = reduced(&barred, &lp);
    assert_eq!(
        carry_model.col_upper[0], barred_model.col_upper[0],
        "a narrow implied bound must materialize identically under the bar"
    );
    assert!(barred_model.col_upper[0].is_finite());
}

/// **greenbea at scale** (ignored lane): the boxed-column census collapses under the bar and the
/// published optimum holds (large magnitude ⇒ scale-relative band). Iteration counts are
/// deliberately NOT asserted (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)) — the wall/count verdict belongs to the probe and
/// the Sprint ABBA, not this gate.
///
/// Both arms pin the implied layer `Off`, as the fast arm does. The shipped presolve runs the layer
/// in `Admit` since ADR 0072 (the certified implied-bound layer and the layer-fed dual pin are the
/// shipped presolve default), and under either non-`Off` mode the bar is ignored by design (the
/// layer subsumes it), so on the shipped config the census cannot move: measured 3064 in both arms.
/// With the layer off the bar still does its job: 3166 boxed columns → 2682 (measured 2026-09-18).
#[test]
#[ignore = "slow Netlib LP (greenbea); run with --run-ignored to gate the bar at scale"]
fn greenbea_bar_collapses_the_boxed_census_and_holds_the_published_optimum() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea fixture parses");

    let carry = DefaultPresolve::shipped().implied_layer(ImpliedLayer::Off);
    let barred = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .implied_width_bar(Some(1e4));

    let carry_model = reduced(&carry, &lp);
    let barred_model = reduced(&barred, &lp);
    assert!(
        boxed_columns(&barred_model) < boxed_columns(&carry_model),
        "greenbea: the bar must strictly reduce the boxed-column census ({} !< {})",
        boxed_columns(&barred_model),
        boxed_columns(&carry_model)
    );

    const GREENBEA_OPT: f64 = -72555248.129846;
    let band = 1e-6 * (1.0 + GREENBEA_OPT.abs());
    let carry_opt = optimum_via(&carry, &lp);
    let barred_opt = optimum_via(&barred, &lp);
    assert!(
        (carry_opt - GREENBEA_OPT).abs() < band,
        "greenbea carry optimum {carry_opt} != published {GREENBEA_OPT}"
    );
    assert!(
        (barred_opt - GREENBEA_OPT).abs() < band,
        "greenbea barred optimum {barred_opt} != published {GREENBEA_OPT}"
    );
}
