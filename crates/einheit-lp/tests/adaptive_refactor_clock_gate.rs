//! **The instance-adaptive refactorize-clock lever gate** — same-optimum + non-vacuity for the three-class
//! synthetic-clock router (the lever-gate skill's two arms).
//!
//! The predictor only *chooses among* α values the clock already supports — every one of them a
//! shipped-correct path since ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default) — so the correctness question is narrow: arming
//! `adaptive_refactor_clock` must not change the answer. The non-vacuity question is the one a
//! router owes, and for THIS knob it has a sharper form than "the route was recorded". The clock
//! runs on every update regardless, so a recorded route is a firing canary, not proof the knob
//! changed work: two α values can produce the identical refactorize schedule. The arm below
//! therefore demands a probe where the router leaves the shipped constant **and** the refactorize
//! count moves — the same rule the training labels are screened on
//! (2026-07-31-a-label-needs-non-vacuity (A training label needs non-vacuity — don't label a row where the knob changed no work) — a training label needs non-vacuity: don't label a row where the knob changed no work).
//!
//! The probe pool must land INSIDE the fitted per-class evidence boxes, or every probe abstains to
//! the constant and the gate is vacuous through no fault of the router. The two `clock-probe-*.mps`
//! fixtures are therefore minted from corpus rows the fitted tree routes to each deviation class —
//! by construction inside the boxes their own evidence built. A re-fit moves those boxes, so
//! re-mint the fixtures (`predict/`'s probe picker) rather than relaxing the assertions.

mod common;

use common::{FeasBand, assert_same_optimum, fixture};
use einheit_lp::adaptive::instance::{ModelDims, RefactorClockRoute, refactor_clock};
use einheit_lp::basis::SparseLu;
use einheit_lp::builder::LpBuilder;
use einheit_lp::mps::parse_mps;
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
        // Minted from corpus rows the fitted tree routes to each deviation, so they sit inside the
        // per-class evidence boxes their own rows built. Without them every probe abstains.
        (
            "clock-probe-off".into(),
            parse_mps(&fixture("clock-probe-off.mps")).expect("parse clock-probe-off fixture"),
        ),
        (
            "clock-probe-alpha1".into(),
            parse_mps(&fixture("clock-probe-alpha1.mps")).expect("parse clock-probe-alpha1"),
        ),
    ]
}

fn solve(lp: &Lp, opts: &simplex::Options) -> einheit_lp::Solution {
    simplex::solve_with_pricing(lp, opts, SparseLu::new(lp.num_rows()), Devex::new())
}

fn armed() -> simplex::Options {
    simplex::Options {
        adaptive_refactor_clock: Some(true),
        ..simplex::Options::default()
    }
}

#[test]
fn the_router_is_not_constant_over_the_probe_pool() {
    let routes: Vec<(String, RefactorClockRoute)> = probe_pool()
        .iter()
        .map(|(n, lp)| (n.clone(), refactor_clock(&ModelDims::of(lp))))
        .collect();
    assert!(
        routes.iter().any(|(_, r)| *r != RefactorClockRoute::Carry),
        "every probe routed to the shipped constant ({routes:?}) — a router that never deviates \
         is vacuous. Either the fit collapsed, or a re-fit moved the evidence boxes out from under \
         the fixtures; re-mint them rather than relaxing this."
    );
}

#[test]
fn a_deviating_route_actually_changes_the_refactorize_schedule() {
    // The non-vacuity arm proper, in the sharper form this knob demands. Over the pool there must
    // exist a probe where the router leaves the shipped constant AND the solver's own refactorize
    // count moves. Recording a route proves only that the predictor ran; two alpha values can
    // produce the identical schedule, so only the count proves the knob changed WORK — the same
    // quantity the training labels are screened on (2026-07-31-a-label-needs-non-vacuity (A training label needs non-vacuity — don't label a row where the knob changed no work)).
    let mut deviating = 0usize;
    let mut count_moved = 0usize;
    for (name, lp) in probe_pool() {
        if refactor_clock(&ModelDims::of(&lp)) == RefactorClockRoute::Carry {
            continue;
        }
        deviating += 1;
        let carry = solve(&lp, &simplex::Options::default());
        let predicted = solve(&lp, &armed());
        assert_eq!(carry.status, Status::Optimal, "{name}");
        assert_eq!(predicted.status, Status::Optimal, "{name}");
        if predicted.refactorizes != carry.refactorizes {
            count_moved += 1;
        }
    }
    assert!(
        deviating > 0,
        "no probe deviates — see the_router_is_not_constant_over_the_probe_pool"
    );
    assert!(
        count_moved > 0,
        "{deviating} probe(s) routed away from the shipped constant, but not one changed the \
         refactorize count — the router is firing without changing any work, which is exactly the \
         vacuous label the screen refuses."
    );
}

#[test]
fn same_optimum_with_the_router_armed_and_the_route_recorded() {
    for (name, lp) in probe_pool() {
        let carry = solve(&lp, &simplex::Options::default());
        assert_eq!(carry.status, Status::Optimal, "{name}: carry must solve");
        assert_eq!(
            carry.adaptive_refactor_clock, None,
            "{name}: the router is default-off; the carry must record no route"
        );

        let predicted = solve(&lp, &armed());
        assert_eq!(
            predicted.status,
            Status::Optimal,
            "{name}: armed must solve"
        );

        // Same optimum: the router may change the path, never the answer (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). The
        // shared oracle also checks the point is feasible and objective-consistent.
        assert_same_optimum(&name, &lp, &carry, &predicted, FeasBand::Absolute);

        // The recorded route must agree with the pure tree on the same features — the plumbing
        // applies what the tree chose, not something else.
        let route = predicted
            .adaptive_refactor_clock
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
    assert!(predicted.adaptive_refactor_clock.is_some());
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
        adaptive_refactor_clock: Some(true),
        ..simplex::Options::default()
    };
    let routed = solve(&lp, &pinned);
    if routed.adaptive_refactor_clock == Some(RefactorClockRoute::Carry) {
        assert_eq!(
            routed.refactorizes, carry.refactorizes,
            "routing to the carry class must run the compiled default's schedule exactly"
        );
    }
}
