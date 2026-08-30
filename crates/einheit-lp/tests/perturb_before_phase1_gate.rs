//! **The perturb-before-phase-1 correctness gate.**
//!
//! `DualConfig::perturb_before_phase1` applies the dual cost perturbation at the *entry* of the
//! bound-flip phase 1 — the published timing (Koberstein 2005; Huangfu & Hall 2018): the
//! synthetic subproblem runs on perturbed costs and the perturbation is carried through the
//! handoff into the true-bounds phase 2, where the carry's own exits strip it before any status is
//! declared and before the primal cleanup. The carry runs the subproblem at the exact costs and
//! perturbs only at the handoff (ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)).
//!
//! Perturbing costs changes the pivot sequence (Category-B) — the correctness contract is **same
//! optimum**, never iteration counts (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Every assertion is observable: status,
//! objective, feasibility, and the public `perturb_before_phase1_applied` counter.
//!
//! ## What each gate proves
//!
//! * **PBP-1 — the compiled default** ([`perturb_before_phase1_default_is_off`]): pins
//!   `Options::default().dual.perturb_before_phase1 == false` — a default-off race arm; the carry
//!   perturbs at the handoff. A flip lands here deliberately, with its ABBA.
//! * **PBP-2 — fires + same optimum** ([`perturb_before_phase1_fires_and_reaches_same_optimum`]):
//!   on 25fv47 and degen3 the lever engages — `perturb_before_phase1_applied > 0` armed, `== 0`
//!   under the carry (guard-only, the non-vacuity proof) — and both arms reach the same optimum,
//!   point feasible. The handoff counter reads `0` armed: the entry perturbation is the one carried
//!   through, never re-drawn at the handoff.
//! * **PBP-3 — the fixture must be one the lever acts on**: the same arms assert the carry's
//!   handoff perturbation fires on those fixtures (`perturb_bound_flip_applied > 0` under the
//!   carry), so the `== 0` read on the armed arm is the carry-through and not a solve that never
//!   perturbed at all.
//! * **PBP-4 — the storm cell at scale (slow, `#[ignore]`)**
//!   ([`perturb_before_phase1_holds_optimum_at_scale`]): greenbea — fires, same optimum, feasible.
//!
//! Presolve is pinned **off** on every solve here, so the gate measures the perturbation's timing
//! alone.

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::model::Lp;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Driver, DualConfig, EdgeWeightMode, Options, PresolveMode, solve};
use einheit_lp::solution::Solution;

/// Solve `lp` with the dual carry, presolve pinned off, toggling only `perturb_before_phase1`.
fn dual_arm(lp: &Lp, perturb_before_phase1: bool) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual: DualConfig {
                perturb_before_phase1,
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// The two arms on one fixture: same optimum, the lever fired (guard-only counter), the carry a
/// true control, and the fixture one where the perturbation is applied at all.
fn gate(name: &str, band: FeasBand) {
    let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let carry = dual_arm(&lp, false);
    let armed = dual_arm(&lp, true);
    assert_same_optimum(name, &lp, &carry, &armed, band);
    assert_lever_fired(
        armed.perturb_before_phase1_applied,
        carry.perturb_before_phase1_applied,
        &format!("{name}: costs perturbed at the bound-flip phase-1 entry"),
    );
    // PBP-3: the carry perturbs this fixture at the handoff, so the armed arm's `0` there is the
    // carry-through of the entry perturbation and not a near-optimal gate that skipped both.
    assert!(
        carry.perturb_bound_flip_applied > 0,
        "{name}: the carry must perturb at the handoff on this fixture, or the armed arm's \
         handoff read below is vacuous (got {})",
        carry.perturb_bound_flip_applied
    );
    assert_eq!(
        armed.perturb_bound_flip_applied, 0,
        "{name}: the entry perturbation is carried through the handoff, never re-drawn there"
    );
}

// =================================================================================================
// PBP-1 — the compiled default, pinned.
// =================================================================================================

/// **PBP-1.** The shipped default is `false`: a default-off race arm. A flip lands here
/// deliberately, with the ABBA that justifies it, never by accident.
#[test]
fn perturb_before_phase1_default_is_off() {
    assert!(
        !Options::default().dual.perturb_before_phase1,
        "perturb_before_phase1 is a default-off race arm — the carry perturbs at the handoff \
         (ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)); a flip needs its ship-gate"
    );
}

// =================================================================================================
// PBP-2 / PBP-3 — fires (non-vacuity) + same optimum, on a fixture the perturbation acts on.
// =================================================================================================

/// **PBP-2 / PBP-3.** 25fv47 (the sparse storm fixture) and degen3 (the degenerate cell): the
/// lever perturbs costs at the phase-1 entry (guard-only counter, `0` under the carry), carries
/// them through the handoff (handoff counter `0` armed, `> 0` under the carry) and reaches the
/// same optimum, feasible.
#[test]
fn perturb_before_phase1_fires_and_reaches_same_optimum() {
    gate("25fv47.mps", FeasBand::Relative);
    gate("degen3.mps", FeasBand::Relative);
}

// =================================================================================================
// PBP-4 — the storm cell at scale (slow lane).
// =================================================================================================

/// **PBP-4.** greenbea. Slow: run with `--run-ignored all`.
#[test]
#[ignore = "slow (greenbea, two full dual solves); --run-ignored lane"]
fn perturb_before_phase1_holds_optimum_at_scale() {
    gate("greenbea.mps", FeasBand::Relative);
}
