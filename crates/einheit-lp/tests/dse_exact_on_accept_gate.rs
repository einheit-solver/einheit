//! **The DSE exact-on-accept correctness gate.**
//!
//! `DseConfig::exact_on_accept` replaces the accepted leaving row's *stored* DSE weight with the
//! exact `ρᵀρ` (already in hand from the CHUZR BTRAN) **before** the Forrest–Goldfarb recurrence
//! consumes it — the same write HiGHS makes in its own row-choice step, on
//! accept and reject alike. The carry writes the exact value back only on a **reject**, so its
//! recurrence forms `γ_new = w[p]/α_p²` from an approximation the one-sided accept test bounds only
//! from below; every row the sweep touches inherits that error and the new `w[p]` carries it
//! forward — the rot the mid-solve `m`-BTRAN recompute exists to reset.
//!
//! Changing the weights changes the pivot sequence (Category-B) — the correctness contract is
//! **same optimum**, never iteration/wall counts (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Every assertion here is
//! observable: status, objective, feasibility, and the public `dse_exact_writes` /
//! `dse_rechooses` / `dse_recomputes` diagnostics.
//!
//! ## What each gate proves
//!
//! * **EOA-1 — the compiled default** ([`exact_on_accept_default_is_pinned`]): pins
//!   `Options::default().dual.dse.exact_on_accept == true` (ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) — promoted on the Cruise
//!   ship-gate 0.8670), loudly, so a careless flip back fails here rather than silently changing
//!   what the carry does. `lp.simplex.method.dual.pricing.steepest.exact_on_accept = false` stays selectable as the pre-flip carry.
//! * **EOA-2 — same optimum + fires** ([`exact_on_accept_fires_and_reaches_same_optimum`]): on
//!   25fv47 (`m = 821`, a storm instance) the lever engages — `dse_exact_writes > 0` with it
//!   on, `== 0` under the carry (guard-only, the strongest non-vacuity proof) — and reaches the same
//!   optimum, point feasible. Also pins the mechanism the lever exists for: with the exact weight
//!   fed to the recurrence the CHUZR rejections do not rise (`rechooses_on ≤ rechooses_off`) — a
//!   lever that made rot *worse* would fail here.
//! * **EOA-3 — the storm instance at scale (slow, `#[ignore]`)**
//!   ([`exact_on_accept_holds_optimum_at_scale`]): greenbea, the m-BTRAN recompute storm cell —
//!   fires, same optimum, feasible. `--run-ignored` lane.
//!
//! Presolve is pinned **off** on every solve here, so the gate measures the pricing change
//! alone.

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::simplex::{
    Driver, DseConfig, DualConfig, EdgeWeightMode, Options, PresolveMode, solve,
};
use einheit_lp::solution::Solution;
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

/// Solve `lp` with the dual + DSE carry, presolve pinned off, toggling only
/// `exact_on_accept`. Everything else is `Options::default()`, so the pair isolates the one write.
fn dual_dse(lp: &Lp, exact_on_accept: bool) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual: DualConfig {
                dse: DseConfig {
                    exact_on_accept,
                    ..DseConfig::default()
                },
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// The two arms on one fixture: same optimum, the lever fired (guard-only counter), the carry
/// is a true control, and the rejection count did not rise.
fn gate(name: &str, band: FeasBand) {
    let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let carry = dual_dse(&lp, false);
    let armed = dual_dse(&lp, true);
    assert_same_optimum(name, &lp, &carry, &armed, band);
    assert_lever_fired(
        armed.dse_exact_writes,
        carry.dse_exact_writes,
        &format!("{name}: exact-on-accept writes"),
    );
    // The fixture must exercise the mechanism: the carry has to be rejecting candidates here, or
    // "rejections did not rise" is vacuous.
    assert!(
        carry.dse_rechooses > 0,
        "{name}: the carry recorded no CHUZR rejections — pick a fixture where the weights rot, or \
         the mechanism assertion below proves nothing"
    );
    assert!(
        armed.dse_rechooses <= carry.dse_rechooses,
        "{name}: feeding the exact weight to the recurrence must not INCREASE CHUZR rejections \
         (armed {} > carry {}) — the lever exists to remove that rot",
        armed.dse_rechooses,
        carry.dse_rechooses
    );
}

// =================================================================================================
// EOA-1 — the compiled default, pinned.
// =================================================================================================

/// **EOA-1.** The shipped default is `true` (ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) — the Cruise ship-gate 0.8670, Sprint
/// 0.8095, 22/22 same optimum). A flip back lands here deliberately, with the ABBA that justifies
/// it, never by accident; the pre-flip carry stays selectable as `lp.simplex.method.dual.pricing.steepest.exact_on_accept = false`.
#[test]
fn exact_on_accept_default_is_pinned() {
    assert!(
        Options::default().dual.dse.exact_on_accept,
        "exact_on_accept is part of the compiled carry since ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) — it must be ON by default \
         (the verified Cruise ship-gate win); the pre-flip schedule stays selectable"
    );
}

// =================================================================================================
// EOA-2 — fires (non-vacuity) + same optimum, on the storm fixture.
// =================================================================================================

/// **EOA-2.** 25fv47 (`m = 821`, the storm instance): the lever writes on every accepted
/// DSE row (guard-only counter, `0` under the carry), reaches the same optimum, feasible, and does
/// not raise the CHUZR rejection count.
#[test]
fn exact_on_accept_fires_and_reaches_same_optimum() {
    gate("25fv47.mps", FeasBand::Relative);
}

// =================================================================================================
// EOA-3 — the m-BTRAN storm cell at scale (slow lane).
// =================================================================================================

/// **EOA-3.** greenbea — the recompute-storm cell the write-back machinery was built for. Same
/// arms as EOA-2. Slow: run with `--run-ignored all` (the nightly / hard tier).
#[test]
#[ignore = "slow (greenbea, two full dual solves); --run-ignored lane"]
fn exact_on_accept_holds_optimum_at_scale() {
    gate("greenbea.mps", FeasBand::Relative);
}
