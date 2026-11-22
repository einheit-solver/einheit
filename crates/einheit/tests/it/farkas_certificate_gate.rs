//! **The Farkas-certificate correctness gate** — the box-interval proof behind every dual
//! `Infeasible` must never certify a feasible LP.
//!
//! The dual declares `Infeasible` only when the no-entering ray passes
//! [`farkas_ray_is_valid`] on fresh factors (the safeguard). That proof used to drop every
//! projected coefficient `|z_j| ≤ feas_tol` absolutely — including coefficients pointing at an
//! **infinite** bound, whose presence is exactly what makes the reachable interval unbounded and
//! the proof impossible (FC-1 is the 1×1 LP it certified). The fix follows HiGHS's approach: accumulate
//! the infinite-side coefficients and refuse the proof once their sum passes a small-value threshold
//! (1e-9), refine the ray by relative contribution, and sum in quad precision; the certificate now does
//! the same (compensated sums).
//!
//! **What this gate does NOT cover — pilot87.** The rewrite was prompted by pilot87 returning
//! `Infeasible` under `lp.simplex.method.dual.perturbation.on_boundflip_phase1`; that status was **not** a certificate error.
//! The rewritten proof still certified — with a gap of `12.68`, exact — because presolve had
//! reduced the feasible pilot87 to a genuinely infeasible model (catastrophic cancellation in the
//! propagation activity, gated in `presolve_activity_cancellation_gate.rs`). The solver
//! was proving the model it was given. FC-4 stays as the end-to-end reproducer for both fixes.
//!
//! * **FC-1** ([`dust_on_an_unbounded_column_is_not_a_certificate`]): the exact shape of the hole —
//!   a feasible LP whose ray projects to `1e-8` on a column with an infinite upper bound. The old
//!   drop erased the coefficient and "proved" infeasibility; the proof must fail.
//! * **FC-2** ([`genuine_infeasibility_still_certifies`]): a contradictory pair of rows still
//!   certifies through the solver (`Infeasible` + a valid ray), including at large magnitudes.
//! * **FC-3** ([`sub_noise_dust_does_not_forbid_a_proof`]): infinite-side dust *below* the bar
//!   (1e-12) is round-off, and a genuine proof still goes through — the bar is a floor, not a wall.
//! * **FC-4** ([`pilot87_is_never_declared_infeasible`], slow, `#[ignore]`): pilot87 presolve ON
//!   under `lp.simplex.method.dual.perturbation.on_boundflip_phase1` — the reproducer — must not return `Infeasible`
//!   (`Optimal`, or an honest `IterationLimit`).

use crate::common;

use common::{OPT_TOL, cache_dirs};
use einheit::lp::farkas_ray_is_valid;
use einheit::lp::simplex::{DualConfig, Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;
use einheit::model::{Model, Sense};

/// A one-column, one-row LP: `c · x0 ≥ 1`, `0 ≤ x0 ≤ ub`.
fn one_by_one(c: f64, ub: f64) -> Model {
    Model {
        name: "one-by-one".into(),
        sense: Sense::Minimize,
        obj: vec![1.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 1],
        row_idx: vec![0],
        val: vec![c],
        col_lower: vec![0.0],
        col_upper: vec![ub],
        row_lower: vec![1.0],
        row_upper: vec![f64::INFINITY],
        col_type: Vec::new(),
        col_names: vec!["x0".into()],
        row_names: vec!["c0".into()],
    }
}

/// **FC-1.** `1e-8·x0 ≥ 1`, `x0 ∈ [0, ∞)` is feasible (`x0 = 1e8`). The ray `y = (1)` projects to
/// `z0 = 1e-8` on a column whose upper bound is infinite, so `z·x` reaches `+∞` and no gap exists.
/// The old certificate dropped `|z0| ≤ 1e-7`, read `z·x ∈ [0, 0]` against `yᵀs ∈ [1, ∞)`, and
/// certified infeasibility of a feasible LP.
#[test]
fn dust_on_an_unbounded_column_is_not_a_certificate() {
    let lp = one_by_one(1e-8, f64::INFINITY);
    assert!(
        !farkas_ray_is_valid(&lp, &[1.0], OPT_TOL),
        "a 1e-8 coefficient on a column with an infinite bound makes the interval unbounded — \
         this feasible LP must not be certified infeasible"
    );
    // And the solver itself must not declare it: the LP is feasible.
    let sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    // `1e-8` is below the pivot tolerance, so the dual may honestly refuse to pivot on it and
    // stop at `IterationLimit`; what it must never do is *prove* the feasible LP infeasible.
    assert_ne!(
        sol.status,
        Status::Infeasible,
        "the LP is feasible (x0 = 1e8) — a sub-pivot-tolerance coefficient is an honest stall, \
         never a proof (got {:?})",
        sol.status
    );
}

/// **FC-2.** `x0 + x1 ≥ 5` and `x0 + x1 ≤ 2` contradict; the solver proves it and the ray
/// certifies — at unit magnitude and at 1e6, where compensated sums must keep the gap honest.
#[test]
fn genuine_infeasibility_still_certifies() {
    for scale in [1.0, 1e6] {
        let lp = Model {
            name: "contradictory".into(),
            sense: Sense::Minimize,
            obj: vec![1.0, 1.0],
            obj_offset: 0.0,
            col_ptr: vec![0, 2, 4],
            row_idx: vec![0, 1, 0, 1],
            val: vec![-scale, scale, -scale, scale],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![f64::INFINITY, f64::INFINITY],
            row_lower: vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            row_upper: vec![-5.0 * scale, 2.0 * scale],
            col_type: Vec::new(),
            col_names: vec!["x0".into(), "x1".into()],
            row_names: vec!["c0".into(), "c1".into()],
        };
        let sol = solve(
            &lp,
            &Options {
                presolve: PresolveMode::Off,
                ..Options::default()
            },
        );
        assert_eq!(
            sol.status,
            Status::Infeasible,
            "scale {scale}: the dual must prove it"
        );
        let ray = sol
            .farkas_ray
            .as_ref()
            .expect("an Infeasible dual carries a ray");
        assert!(
            farkas_ray_is_valid(&lp, ray, OPT_TOL),
            "scale {scale}: the ray must certify: {ray:?}"
        );
    }
}

/// **FC-3.** The infinite-side bar is a noise floor: a coefficient of `1e-12` on an unbounded column
/// is round-off, and a genuine proof still goes through. Two columns: `x0` unbounded above with
/// coefficient `1e-12`, `x1 ∈ [0, 1]` with coefficient `1`; the row `1e-12·x0 + x1 ≤ −1` is
/// infeasible (`x1 ≥ 0`), and the ray `y = (−1)` … projects to `z = (−1e-12, −1)`: `z·x ∈ [−1, 0]`
/// (the dust below the bar), `yᵀs ∈ [1, ∞)` — disjoint, certified.
#[test]
fn sub_noise_dust_does_not_forbid_a_proof() {
    let lp = Model {
        name: "dust-below-bar".into(),
        sense: Sense::Minimize,
        obj: vec![0.0, 0.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 1, 2],
        row_idx: vec![0, 0],
        val: vec![1e-12, 1.0],
        col_lower: vec![0.0, 0.0],
        col_upper: vec![f64::INFINITY, 1.0],
        row_lower: vec![f64::NEG_INFINITY],
        row_upper: vec![-1.0],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into()],
    };
    assert!(
        farkas_ray_is_valid(&lp, &[-1.0], OPT_TOL),
        "1e-12 of infinite-side dust is below the noise floor — the genuine proof must stand"
    );
}

/// **FC-4.** The reproducer: pilot87 (Netlib, presolve ON, the tier's cached copy) under
/// `lp.simplex.method.dual.perturbation.on_boundflip_phase1` was declared `Infeasible` after 3975 pivots. It must not be — pilot87
/// is feasible (published optimum 301.7103473). `Optimal` or an honest resource/numerical stop are
/// both acceptable; a false status is not. Slow (a large ill-conditioned LP), `--run-ignored`.
#[test]
#[ignore = "large Netlib LP (pilot87), minutes; --run-ignored lane"]
fn pilot87_is_never_declared_infeasible() {
    let path = cache_dirs("netlib")
        .into_iter()
        .map(|d| d.join("pilot87.mps"))
        .find(|p| p.exists());
    let Some(path) = path else {
        panic!(
            "pilot87.mps not found in the test instance cache — run `cargo run -p einheit \
             --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let text = std::fs::read_to_string(&path).expect("read pilot87");
    let lp = parse_mps(&text).expect("pilot87 must parse");
    let sol = solve(
        &lp,
        &Options {
            dual: DualConfig {
                perturb_on_boundflip_phase1: true,
                ..DualConfig::default()
            },
            max_iters: 20_000,
            ..Options::default()
        },
    );
    assert_ne!(
        sol.status,
        Status::Infeasible,
        "pilot87 is feasible — an Infeasible here is a false certificate or a presolve-manufactured model"
    );
    if sol.status == Status::Optimal {
        assert!(
            (sol.objective - 301.710_347_3).abs() <= 1e-4 * 301.7,
            "pilot87 optimum {} vs published 301.7103473",
            sol.objective
        );
    }
}
