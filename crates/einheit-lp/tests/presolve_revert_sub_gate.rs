//! **revert-arm substitution mode — correctness gate.** The gate\'s REVERT arm re-runs
//! presolve pinned to the **single-substitution-per-pass** fixpoint — one doubleton substitution,
//! then every rule re-swept, per outer pass. On B&B-node shapes that is the **fixpoint drip**:
//! binkar10_1\'s root (aggressive reduction 19.5% < the 0.20 gate → REVERT) measured 201 passes /
//! 98.7 ms to drain 200 substitutions the aggressive arm\'s multi-sub took in 2 passes
//! (`2026-07-22-node-phase-map (Increment 1: the node-leg phase map over the sampled depth ladder (root/mid/deep x five instances, iter-profile + stats + presolve-profile). Three loss classes named: (1) a PRESOLVE FIXPOINT DRIP — binkar10_1 root runs 201 presolve passes, 98.7ms (depeq rebuild 48.6ms + propagate 18.4 + dominated 15.9 + forcing 15.2) to remove 200 rows, 4-6x the entire solve; (2) the whole solve is the phase-1 arc (dual_loop.iters=1 everywhere) - cold-start dual-feasibility work of 440-1100 pivots/node; (3) per-iter costs carry heavy-tier defaults: eta chains run ~115 updates between rebuilds at m~600-1000 (rebuilds cost only 80-300us here), ftupd 3.3-4.3us + resync tail 2.6-3.5us per pivot.)`). The lever ([`DefaultPresolve::revert_multi_sub`] /
//! `lp.simplex.presolve.revert_sub = "multi" | "single"`) lets the revert arm inherit the shipped
//! multi-substitution + drain-cursor machinery (strict carry fill rules unchanged) — the/
//! same-fixpoint-family argument, so a same-optimum (order-may-differ) change, gated two-arm:
//!
//! * **Reduction-power parity + same-optimum** — both arms reach the same reduced dimensions and
//!   the identical optimum end-to-end, on a crafted revert-triggering doubleton chain and the
//!   Netlib roster.
//! * **Non-vacuity** — on the crafted chain the multi arm must take strictly FEWER outer passes
//!   (`PresolveResult::passes`, the observable); equal counts mean the seam is dead.
//! * **Default pinning** — the no-flag `shipped()` config equals the single arm bit-for-bit (the
//!   pre-carry) until a deliberate flip changes it.

use einheit_lp::presolve::{DefaultPresolve, ImpliedLayer, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode};
use einheit_lp::solution::Status;
use einheit_lp::{Devex, SparseLu, simplex};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense, VarType};

mod common;
use common::fixture;

const OPT_TOL: f64 = 1e-6;
const INF: f64 = f64::INFINITY;

/// Presolve with the given revert-sub arm and solve the reduced model (presolve OFF — the
/// reduced model IS the arm\'s product). Returns (reduced-rows, reduced-cols, passes, objective).
fn arm(lp: &Lp, multi: bool) -> (usize, usize, u32, f64) {
    // ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) retired the keep-gate from `shipped()`; the REVERT arm this file gates only
    // exists behind an explicit `aggregator_row_gate`, so pin an impossible 1.0 bar (every
    // fixture reverts — the pre-0057 shipped path for low-reduction instances).
    // the drip fixture is shaped for the pre-flip carry: layer off, pin off
    let result = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .dual_pin(false)
        .aggregator_row_gate(Some(1.0))
        .revert_multi_sub(multi)
        .presolve(lp);
    assert!(
        matches!(result.status, PresolveStatus::Reduced),
        "presolve must not decide the instance here"
    );
    let reduced = &result.model;
    if reduced.num_rows() == 0 {
        return (
            0,
            reduced.num_cols(),
            result.passes,
            reduced.obj_offset - lp.obj_offset,
        );
    }
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = simplex::solve_with_pricing(
        reduced,
        &opts,
        SparseLu::new(reduced.num_rows()),
        Devex::new(),
    );
    assert_eq!(sol.status, Status::Optimal);
    (
        reduced.num_rows(),
        reduced.num_cols(),
        result.passes,
        sol.objective - lp.obj_offset,
    )
}

/// A minimization LP that (a) triggers the REVERT (aggressive row reduction < 20%) and
/// (b) carries a CHAIN of doubleton equalities the revert arm must substitute one-per-pass.
/// Ten chain links `x_k − x_{k+1} = 1` (each a doubleton substitution) + fifty independent
/// two-var inequality rows that no rule reduces, so the reduction fraction is ~10/60 ≈ 17%.
fn revert_doubleton_chain_lp() -> Lp {
    let chain = 11usize; // x0..x10 — ten doubleton equality links
    let pad_rows = 50usize;
    let n = chain + 2 * pad_rows;
    let mut obj = vec![0.0; n];
    obj[0] = 1.0;
    let mut col_lower = vec![0.0; n];
    let mut col_upper = vec![INF; n];
    // The chain tail anchors the chain\'s value; pad vars live in wide boxes.
    col_lower[chain - 1] = 0.0;
    col_upper[chain - 1] = 100.0;
    // the tail is a COLUMN SINGLETON (it appears only in the last link), so at zero cost the
    // slack-absorption rule folds it into that row's bounds and the chain collapses from the tail
    // instead of dripping — the fixture would stop exercising the drip it exists to measure. A
    // nonzero cost puts it outside the rule (which admits only zero-cost singletons) and restores
    // the ten-link drip.
    obj[chain - 1] = 1.0;
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    for k in 0..chain - 1 {
        let mut c = vec![0.0; n];
        c[k] = 1.0;
        c[k + 1] = -1.0;
        rows.push((c, 1.0, 1.0)); // x_k − x_{k+1} = 1
    }
    for r in 0..pad_rows {
        let (a, b) = (chain + 2 * r, chain + 2 * r + 1);
        let mut c = vec![0.0; n];
        c[a] = 1.0;
        c[b] = 1.0;
        rows.push((c, 1.0, INF)); // x_a + x_b >= 1 — irreducible, keeps the fraction low
        col_upper[a] = 10.0;
        col_upper[b] = 10.0;
        obj[a] = 1.0;
        obj[b] = 2.0;
    }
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
        name: "revert-doubleton-chain".to_string(),
        sense: Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::<VarType>::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    }
}

/// **Parity + same-optimum + non-vacuity on the crafted revert chain.**
#[test]
fn revert_arms_agree_and_multi_takes_fewer_passes() {
    let lp = revert_doubleton_chain_lp();
    let (rows_s, cols_s, passes_s, obj_s) = arm(&lp, false);
    let (rows_m, cols_m, passes_m, obj_m) = arm(&lp, true);
    assert_eq!(rows_s, rows_m, "reduction power must match (rows)");
    assert_eq!(cols_s, cols_m, "reduction power must match (cols)");
    assert!(
        (obj_s - obj_m).abs() <= OPT_TOL * (1.0 + obj_s.abs()),
        "same optimum: single={obj_s} multi={obj_m}"
    );
    assert!(
        passes_m < passes_s,
        "non-vacuity: the multi revert arm must take strictly fewer outer passes \
         (single={passes_s}, multi={passes_m}); equal counts mean the seam is dead \
         (either the LP did not trigger the revert, or the lever is not wired)"
    );
    // The crafted chain has ten links — the single arm must actually drip (≥ 10 passes), or
    // the fixture no longer exercises the drip and the comparison above is weak.
    assert!(
        passes_s > 10,
        "fixture integrity: the single arm should drip one link per pass (passes={passes_s})"
    );
}

/// **Parity + same-optimum, Netlib roster** (with the explicit 1.0 bar every roster instance
/// REVERTS, so the revert arm actually runs on each — post-ADR-0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) this is the only way the
/// arm is reachable at all).
#[test]
fn revert_arms_reach_the_same_optimum_on_the_roster() {
    for name in [
        "afiro.mps",
        "adlittle.mps",
        "maximize.mps",
        "node-lp-root-sct2.mps",
    ] {
        let lp = parse_mps(&fixture(name)).unwrap();
        let (rows_s, cols_s, _, obj_s) = arm(&lp, false);
        let (rows_m, cols_m, _, obj_m) = arm(&lp, true);
        assert_eq!(rows_s, rows_m, "{name}: reduction power must match (rows)");
        assert_eq!(cols_s, cols_m, "{name}: reduction power must match (cols)");
        assert!(
            (obj_s - obj_m).abs() <= OPT_TOL * (1.0 + obj_s.abs()),
            "{name}: same optimum: single={obj_s} multi={obj_m}"
        );
    }
}

/// **Default pinning** — since the flip the shipped `revert_multi_sub` field is TRUE, so
/// whenever a gate is set (ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) removed it from `shipped()`; `lp.simplex.presolve.agg_gate` sets it)
/// the no-extra-flag config IS the multi-substitution revert arm, bit-for-bit;
/// `lp.simplex.presolve.revert_sub = "single"` remains the reachable A arm of history (the default-flip
/// drift trap's escape hatch).
#[test]
fn shipped_default_is_the_multi_sub_revert_arm() {
    let lp = revert_doubleton_chain_lp();
    let gated = || DefaultPresolve::shipped().aggregator_row_gate(Some(1.0));
    let noflag = gated().presolve(&lp);
    let multi = gated().revert_multi_sub(true).presolve(&lp);
    let single = gated().revert_multi_sub(false).presolve(&lp);
    assert_eq!(
        noflag.passes, multi.passes,
        "no-flag default must equal the multi-substitution arm (flip)"
    );
    assert_eq!(
        noflag.model.val, multi.model.val,
        "reduced matrix must be byte-identical to the multi arm"
    );
    assert!(
        single.passes > noflag.passes,
        "the single arm must remain reachable and distinct (drift-trap escape hatch)"
    );
}
