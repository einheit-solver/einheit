//! **#30 per-instance aggregator gate — correctness gate.** The gate
//! ([`DefaultPresolve::aggregator_row_gate`]) keeps the aggressive aggregator reduction only where
//! its **total** row-reduction fraction (`(rows_before − aggressive_rows) / rows_before`, read off the
//! aggressive pass alone — #12) clears a threshold, and otherwise **reverts to the carry-strict
//! result** so a low-reduction instance takes zero risk. It
//! changes *which reduced model the solver sees* per instance — a semantics choice, not a
//! bit-identical edit — so it earns the two-arm lever gate:
//!
//! * **Same-optimum** — every path (carry, aggressive, gate-keep, gate-revert) reaches the identical
//!   optimum end-to-end (`presolve → solve(reduced, presolve OFF) → objective`). The gate never buys
//!   a wrong answer (the soul's *honest and exact*).
//! * **Non-vacuity** — on a fixture where the aggregator genuinely fires (a free column in a
//!   3-nonzero equality the doubleton-only carry leaves in place, per `presolve.rs`'s
//!   `aggregator_free_column_substituted`), the gate is shown to actually DISCRIMINATE: a threshold
//!   below the achieved reduction KEEPS the aggressive model (fewer rows), one above it REVERTS to a
//!   reduced model byte-identical to the carry's. A vacuous fixture (aggregator inert) fails loudly.
//!
//! The threshold itself (total-reduction, pre-registered T≈0.20, #30/#12) is calibrated by the
//! decisive Sprint ABBA, not here; this gate pins the *mechanics* — keep/revert/same-optimum — on a
//! deterministic CI-fast fixture.

use einheit_lp::model::{Lp, Sense};
use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::Status;

const INF: f64 = f64::INFINITY;

/// Dense rows `lo ≤ coeffs·x ≤ hi` + per-column boxes → CSC `Lp` (mirrors the shared solve() shape;
/// same helper as `presolve_multisub_status_preservation.rs`).
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Lp {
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
    Lp {
        name: "agg-gate".into(),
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
        col_type: Vec::new(), // #926: empty ⇒ every variable continuous (LP-relaxation default)
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// The proven-firing aggregator fixture (from `presolve.rs::aggregator_free_column_substituted`):
/// `min x + y + z  s.t.  x + y + z = 6,  2x + y ≤ 10,  x free, y,z ≥ 0`. `x` is free and folds
/// through the 3-nonzero equality (fill-bounded), so the aggregator substitutes it out (drops the
/// column AND the equality row); the doubleton-only carry (max_len 2) leaves the L=3 row in place.
/// Optimum value 6.
fn firing_lp() -> Lp {
    build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0],
        &[(-INF, INF), (0.0, INF), (0.0, INF)],
        &[
            (vec![1.0, 1.0, 1.0], 6.0, 6.0), // x + y + z = 6 (3-nonzero equality)
            (vec![2.0, 1.0, 0.0], -INF, 10.0), // 2x + y <= 10
        ],
    )
}

/// The reduced-model row count after a presolver runs — the gate's decision observable.
fn reduced_rows(p: &DefaultPresolve, lp: &Lp) -> usize {
    p.presolve(lp).model.num_rows()
}

/// The reduced model's `(rows, cols, nnz)` shape — the byte-identity fingerprint of the revert path.
fn shape(p: &DefaultPresolve, lp: &Lp) -> (usize, usize, usize) {
    let m = p.presolve(lp).model;
    (m.num_rows(), m.num_cols(), m.nnz())
}

/// Solve to the optimum through a presolver, with the solver's own presolve OFF so the arm under test
/// is the only reduction applied. The reduced objective carries the original optimum (substituted /
/// fixed contributions fold into `obj_offset`).
fn optimum_via(p: &DefaultPresolve, lp: &Lp) -> f64 {
    let res = p.presolve(lp);
    assert_eq!(
        res.status,
        PresolveStatus::Reduced,
        "fixture must reduce, not conclude"
    );
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(&res.model, &opts);
    assert_eq!(
        sol.status,
        Status::Optimal,
        "reduced model must solve to Optimal"
    );
    sol.objective
}

/// **The gate discriminates AND every path is same-optimum.** Non-vacuity is the `agg_rows <
/// carry_rows` assertion (the aggregator genuinely fires); the keep/revert asserts then prove the
/// threshold actually flips the chosen model.
#[test]
fn gate_keeps_above_threshold_reverts_below_and_stays_same_optimum() {
    let lp = firing_lp();
    let carry = DefaultPresolve::default(); // doubleton-only = the shipped carry
    let aggressive = DefaultPresolve::with_aggregator_fill(5, 20).multi_substitution(true);

    let carry_rows = reduced_rows(&carry, &lp);
    let agg_rows = reduced_rows(&aggressive, &lp);
    // NON-VACUITY: the aggregator removes rows the carry keeps. If this fails the fixture is inert
    // and every gate assertion below would be meaningless.
    assert!(
        agg_rows < carry_rows,
        "aggregator must reduce more rows than the carry (agg {agg_rows} vs carry {carry_rows}) — \
         fixture does not fire the aggregator, the gate test would be vacuous",
    );

    let rows_before = lp.num_rows();
    // The gate's TOTAL row-reduction discriminator (read off the aggressive pass alone — #12), NOT
    // the incremental `(carry_rows − agg_rows)`: the sharper incremental signal needs a second strict
    // presolve whose cost erases the win it protects (#12), and total ranks identically on Sprint.
    let achieved = (rows_before - agg_rows) as f64 / rows_before as f64;
    assert!(achieved > 0.0, "achieved reduction must be positive");

    // KEEP: a threshold just below the achieved fraction → the gated model IS the aggressive model.
    let keep = aggressive.aggregator_row_gate(Some(achieved - 1e-6));
    assert_eq!(
        reduced_rows(&keep, &lp),
        agg_rows,
        "gate must KEEP the aggregator when achieved {achieved} >= threshold",
    );

    // REVERT: a threshold just above the achieved fraction → the gated model reverts to the carry,
    // and is byte-identical (same rows/cols/nnz) to the shipped carry's reduced model.
    let revert = aggressive.aggregator_row_gate(Some(achieved + 1e-6));
    assert_eq!(
        reduced_rows(&revert, &lp),
        carry_rows,
        "gate must REVERT to the carry-strict model when achieved {achieved} < threshold",
    );
    assert_eq!(
        shape(&revert, &lp),
        shape(&carry, &lp),
        "the reverted reduced model must be byte-identical to the shipped carry's",
    );

    // SAME-OPTIMUM: carry, aggressive, keep, revert all reach the identical optimum.
    let carry_opt = optimum_via(&carry, &lp);
    for (label, p) in [
        ("aggressive", &aggressive),
        ("keep", &keep),
        ("revert", &revert),
    ] {
        let opt = optimum_via(p, &lp);
        assert!(
            (opt - carry_opt).abs() <= 1e-9 * carry_opt.abs().max(1.0),
            "{label}: optimum {opt} disagrees with the carry optimum {carry_opt}",
        );
    }
}

/// **`gate = None` is the ungated identity.** The gate's guard early-returns the configured
/// reduction untouched, so a `None` gate on the aggressive config equals the aggressive config.
#[test]
fn gate_none_is_the_ungated_configured_reduction() {
    let lp = firing_lp();
    let aggressive = DefaultPresolve::with_aggregator_fill(5, 20).multi_substitution(true);
    let none = aggressive.aggregator_row_gate(None);
    assert_eq!(
        shape(&none, &lp),
        shape(&aggressive, &lp),
        "gate=None must leave the configured aggressive reduction unchanged",
    );
}

/// **An unreachable threshold rejects every instance → the carry.** The gate keeps when
/// `achieved >= threshold` and `achieved` is a *fraction* of rows removed, so any bar **above 1.0**
/// is unreachable by construction and must always revert — giving a reduced model byte-identical to
/// the shipped carry (the safety floor: any instance can be made carry-identical by an impossible
/// bar).
///
/// **The bar used to be `1.0` and that stopped being impossible (#1446).** With zero-cost
/// singleton-column absorption on, the aggressive arm removes *every* row of this fixture — a 100%
/// reduction — so `achieved >= 1.0` is MET, the gate KEEPS, and no revert happens. Measured:
/// `reject_all` came back identical to `aggressive` (shape `(0,0,0)`, 1 substitution, 2 absorptions)
/// rather than to the carry. The assertion's intent is unchanged; only the choice of bar had to stop
/// relying on "100% is unattainable", which absorption made false.
#[test]
fn gate_reject_all_reverts_to_the_carry() {
    let lp = firing_lp();
    let carry = DefaultPresolve::default();
    let reject_all = DefaultPresolve::with_aggregator_fill(5, 20)
        .multi_substitution(true)
        .aggregator_row_gate(Some(1.5));
    assert_eq!(
        shape(&reject_all, &lp),
        shape(&carry, &lp),
        "an impossible threshold (1.0) must revert every instance to the carry-strict model",
    );
}

/// **The gate is inert when the aggregator is off.** On the carry config (aggregator off), a set
/// threshold must not engage the double-run/revert machinery — the guard requires `aggregator`.
#[test]
fn gate_is_inert_without_the_aggregator() {
    let lp = firing_lp();
    let carry = DefaultPresolve::default();
    let gated_carry = carry.aggregator_row_gate(Some(0.01)); // aggregator still off
    assert_eq!(
        shape(&gated_carry, &lp),
        shape(&carry, &lp),
        "a gate on an aggregator-off config must be a no-op (the carry reduction)",
    );
}
