//! **The #1336 PredictRefactorClock lever gate** — same-optimum + non-vacuity for the three-class
//! synthetic-clock router (the lever-gate skill's two arms).
//!
//! The predictor only *chooses among* α values the clock already supports — every one of them a
//! shipped-correct path since ADR 0017 — so the correctness question is narrow: arming
//! `predict_refactor_clock` must not change the answer. The non-vacuity question is the one a
//! router owes, and for THIS knob it has a sharper form than "the route was recorded". The clock
//! runs on every update regardless, so a recorded route is a firing canary, not proof the knob
//! changed work: two α values can produce the identical refactorize schedule. The arm below
//! therefore demands a probe where the router leaves the shipped constant **and** the refactorize
//! count moves — the same rule the training labels are screened on
//! ([[a-label-needs-non-vacuity]], #1319).
//!
//! **The unit is PARKED** — no fit cleared its pre-registered carry-recall floor, so the shipped
//! router keeps the constant on every instance ([[predict-refactor-clock]] verdict). The
//! non-vacuity arm therefore cannot run yet: there is no deviation to prove changed work. In its
//! place `the_parked_router_keeps_the_constant_everywhere` pins the parked state, so a fit cannot
//! land without this file being rewritten — at which point that arm becomes the real non-vacuity
//! arm (a probe where the router leaves the constant AND `refactorizes` moves), and the probe pool
//! must be rebuilt inside the fitted evidence boxes.

mod common;

use common::{FeasBand, assert_same_optimum, fixture};
use einheit_lp::basis::SparseLu;
use einheit_lp::builder::LpBuilder;
use einheit_lp::mps::parse_mps;
use einheit_lp::predict::{ModelDims, RefactorClockRoute, refactor_clock};
use einheit_lp::pricing::Devex;
use einheit_lp::{Lp, Status, simplex};

/// A diagonal LP `min Σ x_i  s.t.  x_i ≥ 1` — `m` nonzeros, density `1/m`, one nonzero per row:
/// the sparse, shallow-row end of the feature space.
fn diagonal_lp(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("clock-gate-diag");
    for i in 0..m {
        let x = b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY);
        b.add_constraint(format!("r{i}"), &[(x, 1.0)], 1.0, f64::INFINITY);
    }
    b.build().expect("diagonal LP builds")
}

/// A lower-triangular LP `min Σ x_i  s.t.  Σ_{j≤i} x_j ≥ i+1` — density ≈ 0.5 and mean row degree
/// `(m+1)/2`: the dense, deep-row end, and the axis `row_nnz_mean` was added for.
fn triangular_lp(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("clock-gate-tri");
    let vars: Vec<_> = (0..m)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    for i in 0..m {
        let coeffs: Vec<_> = (0..=i).map(|j| (vars[j], 1.0)).collect();
        b.add_constraint(format!("r{i}"), &coeffs, (i + 1) as f64, f64::INFINITY);
    }
    b.build().expect("triangular LP builds")
}

/// A banded LP: each row holds `w` consecutive columns, so mean row degree is `w` while density
/// stays low — the combination that separates `row_nnz_mean` from `density` and from
/// `col_nnz_mean`, which is exactly what the sixth axis exists to express.
fn banded_lp(m: usize, w: usize) -> Lp {
    let mut b = LpBuilder::new().named("clock-gate-band");
    let vars: Vec<_> = (0..m)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    for i in 0..m {
        let coeffs: Vec<_> = (0..w.min(m - i)).map(|k| (vars[i + k], 1.0)).collect();
        b.add_constraint(format!("r{i}"), &coeffs, 1.0, f64::INFINITY);
    }
    b.build().expect("banded LP builds")
}

fn probe_pool() -> Vec<(String, Lp)> {
    vec![
        ("diag-30".into(), diagonal_lp(30)),
        ("diag-400".into(), diagonal_lp(400)),
        ("diag-1000".into(), diagonal_lp(1000)),
        ("tri-30".into(), triangular_lp(30)),
        ("tri-80".into(), triangular_lp(80)),
        ("band-200x8".into(), banded_lp(200, 8)),
        ("band-600x16".into(), banded_lp(600, 16)),
        (
            "midband-probe".into(),
            parse_mps(&fixture("midband-probe.mps")).expect("parse midband-probe fixture"),
        ),
    ]
}

fn solve(lp: &Lp, opts: &simplex::Options) -> einheit_lp::Solution {
    simplex::solve_with_pricing(lp, opts, SparseLu::new(lp.num_rows()), Devex::new())
}

fn armed() -> simplex::Options {
    simplex::Options {
        predict_refactor_clock: Some(true),
        ..simplex::Options::default()
    }
}

#[test]
fn the_parked_router_keeps_the_constant_everywhere() {
    // The parked state, pinned. While no fit has cleared the pre-registered floor the router must
    // be a no-op — plain einheit and an armed run take the identical path, so arming the unit can
    // cost nothing and mean nothing. When a fit lands, THIS test is what forces the gate to be
    // rewritten: it starts failing the moment the router deviates, which is exactly when the real
    // non-vacuity arm (deviation + a moved `refactorizes` count) becomes writable.
    for (name, lp) in probe_pool() {
        assert_eq!(
            refactor_clock(&ModelDims::of(&lp)),
            RefactorClockRoute::Carry,
            "{name}: the parked router must keep the shipped constant — if a fit has landed, \
             replace this arm with the non-vacuity arm the verdict page describes"
        );
        let carry = solve(&lp, &simplex::Options::default());
        let armed_sol = solve(&lp, &armed());
        assert_eq!(
            armed_sol.refactorizes, carry.refactorizes,
            "{name}: a parked router must not move the refactorize schedule"
        );
    }
}

#[test]
fn same_optimum_with_the_router_armed_and_the_route_recorded() {
    for (name, lp) in probe_pool() {
        let carry = solve(&lp, &simplex::Options::default());
        assert_eq!(carry.status, Status::Optimal, "{name}: carry must solve");
        assert_eq!(
            carry.predict_refactor_clock, None,
            "{name}: the router is default-off; the carry must record no route"
        );

        let predicted = solve(&lp, &armed());
        assert_eq!(
            predicted.status,
            Status::Optimal,
            "{name}: armed must solve"
        );

        // Same optimum: the router may change the path, never the answer (REQ-CORRECT-05). The
        // shared oracle also checks the point is feasible and objective-consistent.
        assert_same_optimum(&name, &lp, &carry, &predicted, FeasBand::Absolute);

        // The recorded route must agree with the pure tree on the same features — the plumbing
        // applies what the tree chose, not something else.
        let route = predicted
            .predict_refactor_clock
            .expect("armed ⇒ the route must be recorded");
        assert_eq!(route, refactor_clock(&ModelDims::of(&lp)), "{name}");
    }
}

#[test]
fn same_optimum_on_a_real_netlib_instance() {
    // The synthetic probes place feature vectors; this arm anchors the oracle on a real model
    // (afiro — the roster's canonical small Netlib member, published optimum −464.7531428571).
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro parses");
    let carry = solve(&lp, &simplex::Options::default());
    let predicted = solve(&lp, &armed());
    assert_eq!(carry.status, Status::Optimal);
    assert_eq!(predicted.status, Status::Optimal);
    assert!(predicted.predict_refactor_clock.is_some());
    assert_same_optimum("afiro", &lp, &carry, &predicted, FeasBand::Absolute);
}

#[test]
fn the_carry_route_reproduces_the_compiled_default_exactly() {
    // The `carry` class must BE the shipped constant, not a copy of its value: if
    // DEFAULT_REFACTOR_CLOCK_ALPHA ever moves, a router pinned to the old number would silently
    // become a lever. Pinning the resolved α keeps the class definitional.
    let lp = diagonal_lp(50);
    let carry = solve(&lp, &simplex::Options::default());
    let pinned = simplex::Options {
        predict_refactor_clock: Some(true),
        ..simplex::Options::default()
    };
    let routed = solve(&lp, &pinned);
    assert_eq!(
        routed.predict_refactor_clock,
        Some(RefactorClockRoute::Carry),
        "the parked router routes to the carry class"
    );
    assert_eq!(
        routed.refactorizes, carry.refactorizes,
        "routing to the carry class must run the compiled default's schedule exactly"
    );
}
