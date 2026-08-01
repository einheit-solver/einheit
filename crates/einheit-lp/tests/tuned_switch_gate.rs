//! **The #1296 global predictor switch gate** — `tuned` einheit vs plain einheit.
//!
//! The switch itself computes nothing; it decides *which solver you are measuring*. So its gate is
//! not a numerics gate but a **routing** one, in the lever-gate shape:
//!
//!   * **same optimum** — arming the unit changes the path, never the answer (REQ-CORRECT-05);
//!   * **non-vacuity** — the explicitly armed unit must actually flip the routing on a probe the
//!     shipped tree routes *away* from the static default, proven on the public observable
//!     ([`Solution::predict_dse_batch`]), not on internal state;
//!   * **`tuned` arms only the ADMITTED set** (2026-08-01) — a parked unit
//!     ([`einheit_lp::predict::DSE_BATCH_ADMITTED`] = `false`) records NO route under
//!     `tuned: true`; the tuned lane cannot be made worse than the go-to lane by a unit that lost
//!     its gate;
//!   * **the carry is untouched** — a default `Options` records no route at all, and no arm in the
//!     test tree silently inherits the tuned path (the ADR-0023 arm-pinning discipline: the sweep
//!     is `grep -rn 'tuned:\|--tuned' crates/*/tests`, whose only hits are this file and its CLI
//!     twin `tuned_switch_cli.rs`).
//!
//! The precedence algebra (all four `tuned` × explicit combinations) is unit-tested next to the
//! resolver in `simplex::options`; this file proves the resolved decision reaches a real solve.

mod common;

use common::{FeasBand, assert_same_optimum};
use einheit_lp::basis::SparseLu;
use einheit_lp::builder::LpBuilder;
use einheit_lp::mps::parse_mps;
use einheit_lp::predict::{DseBatchFeatures, dse_batch};
use einheit_lp::pricing::Devex;
use einheit_lp::{Lp, Status, simplex};

/// The **static default** of the knob PredictDseBatch routes: `SparseLu` ships the batched B⁻ᵀ
/// row-norms recompute (#922 / ADR 0010). A prediction equal to this is an affirmation; a
/// prediction differing from it is the deviation the whole unit exists to buy.
const STATIC_DEFAULT_BATCHED: bool = true;

/// A diagonal LP `min Σ x_i  s.t.  x_i ≥ 1` — `m` rows/cols, `m` nonzeros, density `1/m`: the
/// sparse end of the feature space.
fn diagonal_lp(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("tuned-gate-diag");
    for i in 0..m {
        let x = b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY);
        b.add_constraint(format!("r{i}"), &[(x, 1.0)], 1.0, f64::INFINITY);
    }
    b.build().expect("diagonal LP builds")
}

/// A lower-triangular LP `min Σ x_i  s.t.  Σ_{j≤i} x_j ≥ i+1` — density ≈ 0.5: the dense end.
fn triangular_lp(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("tuned-gate-tri");
    let vars: Vec<_> = (0..m)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    for i in 0..m {
        let coeffs: Vec<_> = (0..=i).map(|j| (vars[j], 1.0)).collect();
        b.add_constraint(format!("r{i}"), &coeffs, (i + 1) as f64, f64::INFINITY);
    }
    b.build().expect("triangular LP builds")
}

/// Probes spanning both ends of the corpus's density axis — plus `midband-probe.mps`, a fixture
/// built to sit INSIDE an amendment-2 deviation-evidence box (160×300, 620 nnz), because since
/// the family-box guard a per_row route needs in-box evidence and no synthetic diagonal/
/// triangular shape lands in one (their nnz ≈ rows falls under every box's nnz floor). A re-fit
/// that moves the boxes re-selects via `deviating_probe`; if nothing in this pool deviates any
/// more, regenerate the fixture inside a current box rather than relaxing the expect below.
fn probe_pool() -> Vec<Lp> {
    vec![
        diagonal_lp(30),
        diagonal_lp(400),
        diagonal_lp(1000),
        triangular_lp(30),
        triangular_lp(80),
        parse_mps(&common::fixture("midband-probe.mps")).expect("parse midband-probe fixture"),
    ]
}

/// The probe the **shipped** tree routes away from the static default — the only kind that can
/// prove the switch is not a no-op. Selected by asking the compiled tree rather than hard-coding a
/// shape, so a re-fit (#1287) re-selects instead of silently making this arm vacuous.
fn deviating_probe() -> Lp {
    probe_pool()
        .into_iter()
        .find(|lp| dse_batch(&DseBatchFeatures::of(lp)) != STATIC_DEFAULT_BATCHED)
        .expect(
            "no probe routes away from the static default — the shipped tree is effectively \
             constant over this pool, so `--tuned` would be unobservable; re-fit or widen the pool \
             before shipping (#1296)",
        )
}

fn solve(lp: &Lp, opts: &simplex::Options) -> einheit_lp::Solution {
    simplex::solve_with_pricing(lp, opts, SparseLu::new(lp.num_rows()), Devex::new())
}

/// **Non-vacuity.** On a probe the shipped tree routes away from the static default, arming the
/// unit **explicitly** must make the solve take *that* route — recorded on the public observable.
/// Plain einheit on the same model records nothing at all. (The arm is the explicit per-unit
/// option, not `tuned`: PredictDseBatch is un-admitted, so `--tuned` deliberately does not arm
/// it — that contract has its own arm below.)
#[test]
fn explicit_arm_flips_the_routing_on_a_deviating_probe() {
    let lp = deviating_probe();
    let expected = dse_batch(&DseBatchFeatures::of(&lp));
    assert_ne!(
        expected, STATIC_DEFAULT_BATCHED,
        "probe selection is broken — it must deviate by construction"
    );

    let plain = solve(&lp, &simplex::Options::default());
    assert_eq!(plain.status, Status::Optimal);
    assert_eq!(
        plain.predict_dse_batch, None,
        "plain einheit must run no predictor — a recorded route means the switch leaked into the \
         default"
    );

    let armed = solve(
        &lp,
        &simplex::Options {
            predict_dse_batch: Some(true),
            ..simplex::Options::default()
        },
    );
    assert_eq!(armed.status, Status::Optimal);
    assert_eq!(
        armed.predict_dse_batch,
        Some(expected),
        "the explicitly armed unit must record the tree's route on this probe"
    );

    // Same optimum: the switch changes which kernel runs, never the answer (REQ-CORRECT-05).
    assert_same_optimum(
        &format!("tuned-probe-{}x{}", lp.num_rows(), lp.nnz()),
        &lp,
        &plain,
        &armed,
        FeasBand::Absolute,
    );
}

/// **`tuned` arms only the admitted set (2026-08-01).** PredictDseBatch is un-admitted
/// ([`einheit_lp::predict::DSE_BATCH_ADMITTED`] is `false` — the #1287 verdict), so `tuned: true`
/// must record NO route even on a probe the tree would deviate on: a parked unit cannot make the
/// tuned lane worse than the go-to lane it lost to. If admission ever flips, this arm inverts —
/// the assertion tracks the constant rather than hardcoding today's status.
#[test]
fn tuned_does_not_arm_a_parked_unit() {
    let lp = deviating_probe();
    let tuned = solve(
        &lp,
        &simplex::Options {
            tuned: true,
            ..simplex::Options::default()
        },
    );
    assert_eq!(tuned.status, Status::Optimal);
    let expected = if einheit_lp::predict::DSE_BATCH_ADMITTED {
        Some(dse_batch(&DseBatchFeatures::of(&lp)))
    } else {
        None
    };
    assert_eq!(
        tuned.predict_dse_batch, expected,
        "tuned must arm exactly the admitted set — no more, no less"
    );
}

/// **Both directions live under the armed unit.** Over the pool, the explicitly armed unit must
/// both affirm the static default somewhere and deviate from it somewhere — a predictor that
/// always agrees is indistinguishable from plain einheit, and one that never agrees is a default
/// flip in disguise. (Explicit arm, not `tuned`: the unit is un-admitted.)
#[test]
fn armed_unit_routes_both_ways_over_the_pool_and_preserves_every_optimum() {
    let tuned_opts = simplex::Options {
        predict_dse_batch: Some(true),
        ..simplex::Options::default()
    };
    let (mut affirmed, mut deviated) = (false, false);

    for lp in probe_pool() {
        let plain = solve(&lp, &simplex::Options::default());
        let tuned = solve(&lp, &tuned_opts);
        assert_eq!(plain.status, Status::Optimal);
        assert_eq!(tuned.status, Status::Optimal);
        assert_same_optimum(
            &format!("tuned-pool-{}x{}", lp.num_rows(), lp.nnz()),
            &lp,
            &plain,
            &tuned,
            FeasBand::Absolute,
        );

        let route = tuned
            .predict_dse_batch
            .expect("an explicitly armed unit ⇒ every solve records a route");
        affirmed |= route == STATIC_DEFAULT_BATCHED;
        deviated |= route != STATIC_DEFAULT_BATCHED;
    }

    assert!(
        deviated,
        "tuned einheit never left the static default — the lane is a relabeled plain einheit"
    );
    assert!(affirmed, "tuned einheit never affirmed the static default");
}

/// **Precedence, end to end.** The four combinations are unit-tested on the resolver; this arm
/// proves the two *decisive* ones survive a real solve — an explicit off beats `tuned: true`, and
/// an explicit on beats `tuned: false`.
#[test]
fn explicit_unit_setting_beats_the_master_switch_in_a_real_solve() {
    let lp = deviating_probe();

    let tuned_but_pinned_off = solve(
        &lp,
        &simplex::Options {
            tuned: true,
            predict_dse_batch: Some(false),
            ..simplex::Options::default()
        },
    );
    assert_eq!(
        tuned_but_pinned_off.predict_dse_batch, None,
        "an explicit predictor-off must disarm the unit even under tuned einheit"
    );

    let plain_but_pinned_on = solve(
        &lp,
        &simplex::Options {
            tuned: false,
            predict_dse_batch: Some(true),
            ..simplex::Options::default()
        },
    );
    assert!(
        plain_but_pinned_on.predict_dse_batch.is_some(),
        "an explicit predictor-on must arm the unit with the master switch off"
    );
}
