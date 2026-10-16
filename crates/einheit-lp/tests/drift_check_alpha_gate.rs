//! **alpha cross-check drift signal — correctness gate.** With
//! [`Options::drift_check_alpha`] on, the dual spine's per-pivot drift guard is the same scalar
//! cross-check HiGHS runs (pivot element row-wise vs column-wise,
//! `||α_col|−|α_row|| > 1e-7·min(|α_col|,|α_row|)` after ≥1 eta) instead of the carry's
//! O(nnz B) FTRAN-residual sweep. Refactorize timing may move on instances where either signal
//! fires, so the lever is a same-optimum path change (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)) — never byte-identity in
//! general; on an instance where **neither** signal fires the two arms are bit-identical (the
//! check is a pure read). Non-vacuity is proven deterministically through the
//! [`DebugSeams::drift_alpha_tol`] seam (a negative tolerance force-fires the predicate on every
//! post-eta pivot — no round-off lottery). The wall verdict lives in the
//! `alpha-crosscheck-drift-1151` experiment, never here.

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::simplex::{DebugSeams, Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

/// Solve with the alpha cross-check on/off (presolve off so the roster models are solved as-is).
fn solve_arm(lp: &Lp, alpha: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        drift_check_alpha: alpha,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Same-optimum, fast roster**: the residual-sweep carry (the oracle) vs the cross-check
/// challenger. The signal swap may change refactorize timing; the optimum may not move.
#[test]
fn alpha_check_reaches_same_optimum_on_the_fast_roster() {
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Absolute);
    }
}

/// **Quiet check ⇒ untouched path.** On a small well-conditioned instance neither drift signal
/// fires, and both guards are then pure reads — the two arms must be **bit-identical** (same
/// pivot path, same objective bits). This is the mechanical "the swap is free when quiet" proof;
/// if it ever fails, a drift signal fired on a tiny LP, which is itself worth seeing.
#[test]
fn quiet_check_leaves_the_path_untouched() {
    for name in ["afiro.mps", "adlittle.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let off = solve_arm(&lp, false);
        let on = solve_arm(&lp, true);
        assert_eq!(off.residual_refactorizes, 0, "{name}: residual arm quiet");
        assert_eq!(on.residual_refactorizes, 0, "{name}: alpha arm quiet");
        assert_eq!(off.iters, on.iters, "{name}: quiet arms must not diverge");
        assert_eq!(
            off.objective.to_bits(),
            on.objective.to_bits(),
            "{name}: quiet arms must be bit-identical"
        );
    }
}

/// **Default-pinning (ADR 0020 (the alpha cross-check is the dual spine's drift signal)).** The no-flag default must be the alpha cross-check arm —
/// bit-identical to an explicit `drift_check_alpha: true` — so a silent re-default cannot make
/// an ABBA's two arms the same lever (the default-flip drift trap). An explicit `false` /
/// `lp.simplex.solves.drift_check_alpha = false` remains the A-arm of history (the residual sweep), still reachable.
#[test]
fn no_flag_default_is_the_alpha_arm() {
    assert!(
        Options::default().drift_check_alpha,
        "ADR 0020 (the alpha cross-check is the dual spine's drift signal): the alpha cross-check is the shipped default"
    );
    let lp = parse_mps(&fixture("adlittle.mps")).expect("parse fixture");
    let default_arm = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    let explicit_on = solve_arm(&lp, true);
    assert_eq!(default_arm.status, explicit_on.status);
    assert_eq!(
        default_arm.objective.to_bits(),
        explicit_on.objective.to_bits()
    );
    assert_eq!(default_arm.iters, explicit_on.iters);
    // The A-arm of history stays reachable and correct (quiet on this fixture ⇒ bit-identical).
    let explicit_off = solve_arm(&lp, false);
    assert_eq!(explicit_off.status, default_arm.status);
}

/// **Non-vacuity (deterministic).** Under the `drift_alpha_tol` seam at a **negative** tolerance
/// the multiply-form predicate fires on every post-eta pivot (`diff ≥ 0 > tol·min` whenever the
/// pivot is genuinely nonzero — no dependence on accumulated round-off), so the ON arm must
/// refactorize through the cross-check path (`residual_refactorizes > 0`) and still reach the
/// oracle's optimum. The OFF arm must **ignore** the seam entirely (it scopes to the alpha
/// predicate, not the residual sweep) — proving the flag genuinely routes the signal.
#[test]
fn cross_check_fires_under_the_forced_tolerance_and_holds_the_optimum() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("parse fixture");
    let seamed = |alpha: bool| {
        solve(
            &lp,
            &Options {
                presolve: PresolveMode::Off,
                drift_check_alpha: alpha,
                debug: DebugSeams {
                    drift_alpha_tol: Some(-1.0),
                    ..DebugSeams::default()
                },
                ..Options::default()
            },
        )
    };
    let oracle = solve_arm(&lp, false);
    let forced_on = seamed(true);
    let forced_off = seamed(false);
    assert_eq!(forced_on.status, Status::Optimal);
    assert_lever_fired(
        forced_on.residual_refactorizes,
        forced_off.residual_refactorizes,
        "forced alpha cross-check on adlittle",
    );
    assert_same_optimum(
        "adlittle-forced",
        &lp,
        &oracle,
        &forced_on,
        FeasBand::Absolute,
    );
}

/// **Hard tier** — the ill-conditioned heavies where refactorize timing genuinely differs
/// between the two signals (25fv47's residual fires once on the carry; the alpha check reads the
/// same drift as below-tolerance at the pivot element and lets the eta-budget rebuild absorb it —
/// both paths reach the known optimum). Slow large Netlib solves; nightly `--run-ignored all`.
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn alpha_check_holds_the_optimum_at_scale() {
    for name in ["greenbea.mps", "25fv47.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_eq!(challenger.status, Status::Optimal, "{name}");
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Relative);
    }
}
