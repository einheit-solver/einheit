//! **The bound-flip perturbation correctness gate (ADR 0053 (the bound-flip handoff is perturbed like every HiGHS dual solve)).**
//!
//! `DualConfig::perturb_on_boundflip_phase1` applies the cost perturbation at the bound-flip
//! phase-1→2 handoff — the default path every dual solve takes end to end — the way HiGHS perturbs
//! every dual solve at its own start, and strips it before any status is declared and
//! before the primal cleanup. The carry ran the bound-flip path at exact costs; the cost-shift
//! path was already perturbed.
//!
//! Perturbing costs changes the pivot sequence (Category-B) — the correctness contract is **same
//! optimum**, never iteration counts (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Every assertion is observable: status,
//! objective, feasibility, and the public `perturb_bound_flip_applied` counter.
//!
//! ## What each gate proves
//!
//! * **PBF-2 — fires + same optimum** ([`perturb_bound_flip_fires_and_reaches_same_optimum`]):
//!   on 25fv47 and degen3 the lever engages — `perturb_bound_flip_applied > 0` armed, `== 0` under
//!   the carry (guard-only, the non-vacuity proof) — and both arms reach the same optimum, point
//!   feasible. degen3 is the degenerate cell the perturbation exists for.
//! * **PBF-3 — the storm cell at scale (slow, `#[ignore]`)**
//!   ([`perturb_bound_flip_holds_optimum_at_scale`]): greenbea — fires, same optimum, feasible.
//!
//! Presolve is pinned **off** on every solve here, so the gate measures the perturbation
//! alone. The pilot87 `Infeasible` that shadowed this lever's promotion was presolve's, not
//! this lever's — its reproducer is `farkas_certificate_gate::pilot87_is_never_declared_infeasible`.

use crate::common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit::lp::simplex::{Driver, DualConfig, EdgeWeightMode, Options, PresolveMode, solve};
use einheit::lp::solution::Solution;
use einheit::model::Model;
use einheit::model::mps::parse_mps;

/// Solve `lp` with the dual carry, presolve pinned off, toggling only `perturb_on_boundflip_phase1`.
fn dual_arm(lp: &Model, perturb_on_boundflip_phase1: bool) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual: DualConfig {
                perturb_on_boundflip_phase1,
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// The two arms on one fixture: same optimum, the lever fired (guard-only counter), the carry a
/// true control.
fn gate(name: &str, band: FeasBand) {
    let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let carry = dual_arm(&lp, false);
    let armed = dual_arm(&lp, true);
    assert_same_optimum(name, &lp, &carry, &armed, band);
    assert_lever_fired(
        armed.perturb_bound_flip_applied,
        carry.perturb_bound_flip_applied,
        &format!("{name}: costs perturbed at the bound-flip handoff"),
    );
}

// =================================================================================================
// PBF-2 — fires (non-vacuity) + same optimum.
// =================================================================================================

/// **PBF-2.** 25fv47 (the sparse storm fixture) and degen3 (the degenerate cell): the lever
/// perturbs costs at the handoff (guard-only counter, `0` under the carry) and reaches the same
/// optimum, feasible.
#[test]
fn perturb_bound_flip_fires_and_reaches_same_optimum() {
    gate("25fv47.mps", FeasBand::Relative);
    gate("degen3.mps", FeasBand::Relative);
}

// =================================================================================================
// PBF-3 — the storm cell at scale (slow lane).
// =================================================================================================

/// **PBF-3.** greenbea. Slow: run with `--run-ignored all`.
#[test]
#[ignore = "slow (greenbea, two full dual solves); --run-ignored lane"]
fn perturb_bound_flip_holds_optimum_at_scale() {
    gate("greenbea.mps", FeasBand::Relative);
}
