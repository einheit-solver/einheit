//! **The perturbation-scope correctness gate** (`DualConfig::perturb_scope`).
//!
//! `PerturbScope::All` is the published form of the dual simplex's cost perturbation
//! (Koberstein 2005; Huangfu & Hall 2018): every structural's cost is perturbed by its bound
//! type — basic columns included, boxed columns toward `sign(c)` — and every logical by a
//! `1e-12` tie-breaker, regardless of the basis the perturbation is applied at. The carry
//! (`PerturbScope::Nonbasic`) perturbs nonbasic variables only, toward their seat. Both are
//! stripped before any status is declared, so the returned optimum is at the true costs.
//!
//! Perturbing costs changes the pivot sequence — the correctness contract is **same optimum**,
//! never iteration counts (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
//! Every assertion is observable: status, objective, feasibility, and the public
//! `perturb_basic_applied` counter.
//!
//! ## What each gate proves
//!
//! * **PS-1 — the compiled default** ([`perturb_scope_default_is_pinned`]): pins
//!   `Options::default().dual.perturb_scope == PerturbScope::Nonbasic`, so the published scope
//!   only becomes the carry through a deliberate promotion, and the two arms of any ABBA on it
//!   stay distinct configurations.
//! * **PS-2 — fires + same optimum** ([`perturb_scope_all_fires_and_reaches_same_optimum`]): on
//!   25fv47 and degen3 the published scope engages — `perturb_basic_applied > 0` under `All`,
//!   `== 0` under the carry (guard-only: the carry never touches a basic variable, so the count is
//!   the scope's own signature) — and both arms reach the same optimum, point feasible. degen3 is
//!   the degenerate cell the perturbation exists for.
//! * **PS-3 — the storm cell at scale (slow, `#[ignore]`)**
//!   ([`perturb_scope_all_holds_optimum_at_scale`]): greenbea — fires, same optimum, feasible.
//!
//! Presolve is pinned **off** on every solve here, so the gate measures the perturbation alone.

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::model::Lp;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{
    Driver, DualConfig, EdgeWeightMode, Options, PerturbScope, PresolveMode, solve,
};
use einheit_lp::solution::Solution;

/// Solve `lp` with the dual carry, presolve pinned off, toggling only the perturbation's scope.
fn dual_arm(lp: &Lp, perturb_scope: PerturbScope) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual: DualConfig {
                perturb_scope,
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// The two arms on one fixture: same optimum, the published scope fired (guard-only counter),
/// the carry a true control.
fn gate(name: &str, band: FeasBand) {
    let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let carry = dual_arm(&lp, PerturbScope::Nonbasic);
    let published = dual_arm(&lp, PerturbScope::All);
    assert_same_optimum(name, &lp, &carry, &published, band);
    assert_lever_fired(
        published.perturb_basic_applied,
        carry.perturb_basic_applied,
        &format!("{name}: basic costs perturbed under the published scope"),
    );
}

// =================================================================================================
// PS-1 — the compiled default, pinned.
// =================================================================================================

/// **PS-1.** The shipped default is the carry's nonbasic-only scope. A flip lands here
/// deliberately, with the ABBA that justifies it, never by accident.
#[test]
fn perturb_scope_default_is_pinned() {
    assert_eq!(
        Options::default().dual.perturb_scope,
        PerturbScope::Nonbasic,
        "the perturbation's scope is the seat-directed nonbasic-only form until the published \
         scope wins the ship-gate; a promotion re-pins this with its verdict"
    );
}

// =================================================================================================
// PS-2 — fires (non-vacuity) + same optimum.
// =================================================================================================

/// **PS-2.** 25fv47 (the sparse storm fixture) and degen3 (the degenerate cell): the published
/// scope perturbs basic costs (guard-only counter, `0` under the carry) and reaches the same
/// optimum, feasible.
#[test]
fn perturb_scope_all_fires_and_reaches_same_optimum() {
    gate("25fv47.mps", FeasBand::Relative);
    gate("degen3.mps", FeasBand::Relative);
}

// =================================================================================================
// PS-3 — the storm cell at scale (slow lane).
// =================================================================================================

/// **PS-3.** greenbea. Slow: run with `--run-ignored all`.
#[test]
#[ignore = "slow (greenbea, two full dual solves); --run-ignored lane"]
fn perturb_scope_all_holds_optimum_at_scale() {
    gate("greenbea.mps", FeasBand::Relative);
}
