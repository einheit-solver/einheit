//! **The sustain (trusted-recurrence DSE schedule) correctness gate.**
//!
//! `Options::dual_dse_sustain` (default **off**) reshapes the/weight-maintenance schedule
//! around the Forrest–Goldfarb recurrence to HiGHS's: the layer-3 refactorize-tied exact recompute
//! and the periodic floor are disabled (the divergence>9 trigger stays as the only reset), and the
//! rank-1 sweep is never skipped on a refactorized pivot (a drift rebuild re-forms `τ` against the
//! fresh factor; a post-pivot eta-budget rebuild sweeps with the healthy pre-rebuild values). The
//! **`m ≥ DSE_SUSTAIN_MIN_ROWS` (600) economics gate** arms it only where the recompute burden it
//! removes (`m` BTRANs per reset) can pay — a below-bar solve is **byte-identical** to the carry.
//!
//! Changing the refresh schedule changes the pivot sequence (Category-B) — the correctness contract
//! is **same optimum**, never iteration/wall counts (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Every assertion here is
//! observable: status, objective, feasibility, and the public `dse_recomputes`/`iters` diagnostics.
//!
//! ## What each gate proves
//!
//! * **SUS-1 — default-off** ([`sustain_is_off_by_default`]): `Options::default().dual_dse_sustain
//!   == false`. Sustain is an opt-in challenger; the carry keeps the/schedule.
//! * **SUS-2 — below-bar byte-identity** ([`sustain_below_bar_is_byte_identical`]): on small
//!   instances (`m < 600`: afiro, adlittle) the armed flag must change **nothing** — identical
//!   status, bit-identical objective, identical iteration count and recompute count. This is the
//!   certifiable zero-fire guarantee of the economics gate.
//! * **SUS-3 — same optimum + fires above the bar** ([`sustain_fires_and_reaches_same_optimum`]):
//!   on 25fv47 (`m = 821 > 600`, a storm instance) sustain actually engages — strictly fewer
//!   exact recomputes than the carry, which still performs some (non-vacuity on both sides) — and
//!   reaches the same optimum, point feasible.
//! * **SUS-4 — the storm instance at scale (slow, `#[ignore]`)**
//!   ([`sustain_holds_optimum_at_scale`]): greenbea (the m-BTRAN recompute storm sustain exists
//!   for): recomputes strictly fewer, same optimum as the carry, feasible. `--run-ignored` lane.
//!
//! Presolve is pinned **off** on every solve here, so the gate measures the schedule alone.

mod common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, fixture};
use einheit_lp::simplex::{
    Driver, DseConfig, DualConfig, EdgeWeightMode, Options, PresolveMode, solve,
};
use einheit_lp::solution::{Solution, Status};
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

/// Solve `lp` with the dual + DSE carry, presolve pinned off, toggling only `dual_dse_sustain`.
/// Everything else is `Options::default()`, so the pair isolates the schedule change.
fn dual_dse(lp: &Lp, sustain: bool) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual: DualConfig {
                dse: DseConfig {
                    sustain,
                    ..DseConfig::default()
                },
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

// =================================================================================================
// SUS-1 — default-off.
// =================================================================================================

/// **SUS-1 (updated by the promotion).** `dual_dse_sustain` is `true` in `Options::default()`:
/// the verified Sprint ABBA (v2 bar-600, ON B/A 0.9202, all same-optimum, tester-certified) promoted the
/// trusted-recurrence schedule to the compiled carry. The guard now pins the *intended* default
/// loudly — a careless flip back to the recompute schedule fails here. The choice stays pluggable
/// (`lp.simplex.method.dual.pricing.steepest.sustain = false` selects the pre-schedule).
#[test]
fn sustain_is_on_by_default() {
    assert!(
        Options::default().dual.dse.sustain,
        "dual_dse_sustain is part of the compiled carry since the promotion — it must be ON \
         by default (the verified Sprint ABBA win); the pre-schedule stays selectable"
    );
}

// =================================================================================================
// SUS-2 — below the m-bar the armed flag changes nothing (the certifiable zero-fire guarantee).
// =================================================================================================

/// **SUS-2.** With `m < DSE_SUSTAIN_MIN_ROWS` (600) the economics gate leaves the solve byte-identical:
/// same status, bit-identical objective, identical iteration and recompute counts. A drift here
/// means the gate leaked — the per-instance zero-fire guarantee the certification relies on.
#[test]
fn sustain_below_bar_is_byte_identical() {
    for name in ["afiro.mps", "adlittle.mps"] {
        let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
        let carry = dual_dse(&lp, false);
        let armed = dual_dse(&lp, true);
        assert_eq!(
            carry.status,
            Status::Optimal,
            "{name}: carry must be Optimal"
        );
        assert_eq!(
            armed.status,
            Status::Optimal,
            "{name}: armed must be Optimal"
        );
        assert_eq!(
            armed.objective.to_bits(),
            carry.objective.to_bits(),
            "{name}: below the m-bar sustain must be BYTE-identical (objective bits differ)"
        );
        assert_eq!(
            armed.iters, carry.iters,
            "{name}: below the m-bar sustain must take the identical pivot path"
        );
        assert_eq!(
            armed.dse_recomputes, carry.dse_recomputes,
            "{name}: below the m-bar the recompute schedule must be untouched"
        );
        assert_eq!(
            armed.dse_refactor_sweeps, 0,
            "{name}: below the m-bar no sweep may run across a rebuild (the gate must not leak)"
        );
    }
}

// =================================================================================================
// SUS-3 — above the bar: engages (non-vacuity) + same optimum.
// =================================================================================================

/// **SUS-3.** On 25fv47 (`m = 821`, a storm instance) sustain must actually change the
/// schedule — strictly fewer exact recomputes than the carry, which itself performs some (so the
/// same-optimum claim is not vacuous on either side) — and land on the same optimum, feasible.
#[test]
fn sustain_fires_and_reaches_same_optimum() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47.mps must parse");
    let carry = dual_dse(&lp, false);
    let armed = dual_dse(&lp, true);
    assert_eq!(
        carry.status,
        Status::Optimal,
        "25fv47: carry must be Optimal"
    );
    assert_eq!(
        armed.status,
        Status::Optimal,
        "25fv47: sustain must be Optimal"
    );
    assert!(
        carry.dse_recomputes > 0,
        "25fv47: the carry schedule must recompute (else this gate is vacuous)"
    );
    assert!(
        armed.dse_recomputes < carry.dse_recomputes,
        "25fv47: sustain must cut exact recomputes ({} vs carry {}) — the lever's firing proof",
        armed.dse_recomputes,
        carry.dse_recomputes
    );
    // Both halves of the lever must fire: (a) the sweep runs across rebuilds the carry skips…
    assert_eq!(
        carry.dse_refactor_sweeps, 0,
        "25fv47: the carry never sweeps across a rebuild (schedule invariant)"
    );
    assert!(
        armed.dse_refactor_sweeps > 0,
        "25fv47: sustain must sweep across rebuilds (change *a*'s firing proof)"
    );
    assert_close(
        armed.objective,
        carry.objective,
        OPT_TOL,
        "25fv47: sustain vs carry optimum (the schedule cannot change the answer)",
    );
    assert_feasible_and_consistent(&lp, &armed);
}

// =================================================================================================
// SUS-4 — the storm instance at scale (slow; #[ignore] for speed).
// =================================================================================================

/// **SUS-4.** greenbea — the m-BTRAN recompute storm (`m = 2392`, carry ~56 recomputes presolve-off)
/// sustain exists to kill: strictly fewer recomputes, same optimum, feasible.
#[test]
#[ignore = "large Netlib LP — run in the --run-ignored lane"]
fn sustain_holds_optimum_at_scale() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    let carry = dual_dse(&lp, false);
    let armed = dual_dse(&lp, true);
    assert_eq!(
        carry.status,
        Status::Optimal,
        "greenbea: carry must be Optimal"
    );
    assert_eq!(
        armed.status,
        Status::Optimal,
        "greenbea: sustain must be Optimal"
    );
    assert!(
        carry.dse_recomputes > 0 && armed.dse_recomputes < carry.dse_recomputes,
        "greenbea: sustain must cut exact recomputes ({} vs carry {})",
        armed.dse_recomputes,
        carry.dse_recomputes
    );
    assert!(
        carry.dse_refactor_sweeps == 0 && armed.dse_refactor_sweeps > 0,
        "greenbea: sustain must sweep across rebuilds where the carry skips (a={}, carry={})",
        armed.dse_refactor_sweeps,
        carry.dse_refactor_sweeps
    );
    assert_close(
        armed.objective,
        carry.objective,
        OPT_TOL,
        "greenbea: sustain vs carry optimum",
    );
    assert_feasible_and_consistent(&lp, &armed);
}
