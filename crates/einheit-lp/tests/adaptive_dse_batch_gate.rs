//! **The instance-adaptive DSE-recompute lever gate** — same-optimum + non-vacuity for the first
//! instance-adaptive unit (the lever-gate skill's two arms).
//!
//! The predictor only *chooses between* the two already-gated kernel paths (both are
//! shipped-correct), so the correctness question is narrow: arming `adaptive_dse_batch` must not
//! change the answer, and the non-vacuity question is the one a router owes — that the prediction
//! *fired* (recorded on [`Solution::adaptive_dse_batch`]) and that it can *differ from the static
//! default* on a real solve, in **both** directions.
//!
//! The probe models are mostly built (plus one generated committed fixture, `midband-probe.mps`,
//! placed inside an amendment-2 deviation-evidence box) because the gate needs models whose
//! feature vectors land on both sides of the fitted tree's support: a re-fit that collapses
//! every probe onto one route fails this gate — which is correct, because a predictor that never
//! deviates from the default is vacuous and must not ship as one.

mod common;

use common::{FeasBand, assert_same_optimum, fixture};
use einheit_lp::adaptive::instance::{ModelDims, dse_batch};
use einheit_lp::basis::SparseLu;
use einheit_lp::builder::LpBuilder;
use einheit_lp::mps::parse_mps;
use einheit_lp::pricing::Devex;
use einheit_lp::{Lp, Status, simplex};

/// A diagonal LP `min Σ x_i  s.t.  x_i ≥ 1` with `m` rows/cols and `m` nonzeros — optimum `m`,
/// density `1/m`: the **sparse** end of the feature space.
fn diagonal_lp(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("predict-gate-diag");
    for i in 0..m {
        let x = b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY);
        b.add_constraint(format!("r{i}"), &[(x, 1.0)], 1.0, f64::INFINITY);
    }
    b.build().expect("diagonal LP builds")
}

/// A lower-triangular LP `min Σ x_i  s.t.  Σ_{j≤i} x_j ≥ i+1` — `m(m+1)/2` nonzeros, density
/// `(m+1)/2m ≈ 0.5`: the **dense** end (the cutting-stock/blending terrain), still trivially
/// solvable (x = 1 componentwise is optimal).
fn triangular_lp(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("predict-gate-tri");
    let vars: Vec<_> = (0..m)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    for i in 0..m {
        let coeffs: Vec<_> = (0..=i).map(|j| (vars[j], 1.0)).collect();
        b.add_constraint(format!("r{i}"), &coeffs, (i + 1) as f64, f64::INFINITY);
    }
    b.build().expect("triangular LP builds")
}

/// The probe pool spans BOTH axes the corpus covers — sparse diagonals (density 1/m) and dense
/// triangles (density ≈ 0.5) — plus `midband-probe.mps`, a fixture generated INSIDE an
/// amendment-2 deviation-evidence box (160×300, 620 nnz): since the family-box guard, a per_row
/// route needs in-box evidence, and no diagonal/triangular shape lands in one (their nnz ≈ rows
/// falls under every box's nnz floor). If a re-fit moves the boxes and nothing here deviates any
/// more, regenerate the fixture inside a current box rather than relaxing the asserts.
fn probe_pool() -> Vec<Lp> {
    vec![
        diagonal_lp(30),
        diagonal_lp(400),
        diagonal_lp(1000),
        triangular_lp(30),
        triangular_lp(80),
        parse_mps(&fixture("midband-probe.mps")).expect("parse midband-probe fixture"),
    ]
}

#[test]
fn tree_is_not_constant_over_the_probe_pool() {
    let routes: Vec<bool> = probe_pool()
        .iter()
        .map(|lp| dse_batch(&ModelDims::of(lp)))
        .collect();
    assert!(
        routes.iter().any(|&r| r) && routes.iter().any(|&r| !r),
        "the fitted tree routes every probe the same way ({routes:?}) — a constant predictor is \
         vacuous; re-fit or re-scope before shipping "
    );
}

#[test]
fn same_optimum_with_prediction_armed_and_route_recorded_both_directions() {
    let mut seen_batched = false;
    let mut seen_per_row = false;
    for lp in probe_pool() {
        let carry_opts = simplex::Options::default();
        let carry = simplex::solve_with_pricing(
            &lp,
            &carry_opts,
            SparseLu::new(lp.num_rows()),
            Devex::new(),
        );
        assert_eq!(carry.status, Status::Optimal);
        assert_eq!(
            carry.adaptive_dse_batch, None,
            "the predictor is default-off; the carry must record no route"
        );

        let predict_opts = simplex::Options {
            adaptive_dse_batch: Some(true),
            ..simplex::Options::default()
        };
        let predicted = simplex::solve_with_pricing(
            &lp,
            &predict_opts,
            SparseLu::new(lp.num_rows()),
            Devex::new(),
        );
        assert_eq!(predicted.status, Status::Optimal);

        // Same optimum: the predictor may change the path, never the answer (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
        // The shared oracle also checks the point is feasible + objective-consistent.
        assert_same_optimum(
            &format!("probe-{}x{}", lp.num_rows(), lp.nnz()),
            &lp,
            &carry,
            &predicted,
            FeasBand::Absolute,
        );

        // Non-vacuity arm 1: the prediction fired and was recorded.
        let route = predicted
            .adaptive_dse_batch
            .expect("adaptive_dse_batch armed ⇒ the route must be recorded");
        // The recorded route must agree with the pure tree on the same features.
        assert_eq!(route, dse_batch(&ModelDims::of(&lp)));
        seen_batched |= route;
        seen_per_row |= !route;
    }

    // Non-vacuity arm 2: over the pool, the predictor deviated from the static default at least
    // once (per_row seen) AND affirmed it at least once (batched seen) — both directions live.
    assert!(
        seen_per_row,
        "no probe routed per_row — the predictor never deviates from the static default (vacuous)"
    );
    assert!(
        seen_batched,
        "no probe routed batched — the static default's regime went unseen"
    );
}

#[test]
fn same_optimum_on_a_real_netlib_instance() {
    // The synthetic probes place feature vectors; this arm anchors the oracle on a real model
    // (afiro — the roster's canonical small Netlib member, published optimum −464.7531428571).
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro parses");
    let carry = simplex::solve_with_pricing(
        &lp,
        &simplex::Options::default(),
        SparseLu::new(lp.num_rows()),
        Devex::new(),
    );
    let predict_opts = simplex::Options {
        adaptive_dse_batch: Some(true),
        ..simplex::Options::default()
    };
    let predicted = simplex::solve_with_pricing(
        &lp,
        &predict_opts,
        SparseLu::new(lp.num_rows()),
        Devex::new(),
    );
    assert_eq!(carry.status, Status::Optimal);
    assert_eq!(predicted.status, Status::Optimal);
    assert!(predicted.adaptive_dse_batch.is_some());
    assert_same_optimum("afiro", &lp, &carry, &predicted, FeasBand::Absolute);
}
