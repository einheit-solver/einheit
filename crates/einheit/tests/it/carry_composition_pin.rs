//! **The carry-identity pin — component half** (Phase 5).
//!
//! The shipped carry is a *composition*: seven per-pivot components (basis, primal pricing, primal
//! ratio test, orchestrator, dual pricer, dual ratio test, dual phase 1) that `Options::default()`
//! resolves to when the solve is configured. Nothing forces those run-time selectors and the
//! written-down carry to agree — the `EdgeWeightMode` *selector* and the dual pricer it resolves to
//! are different things — so a flipped selector, a re-pointed resolution, or a moved `#[default]`
//! variant could silently change what ships.
//!
//! This is the guardrail for that. `Solution::composition` reports the components **that actually
//! ran**, built from the solver's own components rather than from a table describing them, so it
//! cannot drift from the truth. [`carry_composition`] names the composition we *intend* to ship.
//! The pin is that the two agree under `Options::default()`.
//!
//! ## The two halves of the guardrail
//!
//! Paired with the `carry_identity_is_pinned` golden, which pins the default `Options`
//! **values** (a moved tolerance, a flipped bool). This one pins the default **component identity**.
//! Either can move without the other noticing, so both exist. Changing the carry stays allowed — it
//! just cannot happen silently: a deliberate promotion updates the pin in the same PR as the default
//! it promotes, exactly as it re-captures the fingerprint.
//!
//! ## Why the second test
//!
//! A reporter that returned a constant would pass the pin and prove nothing. The non-vacuity arm
//! flips one selector off the carry and asserts the reported composition *moves* — so the pin can
//! only be green because the selectors really do steer the composition.
//!
//! ## On `type_name` not being a stable format
//!
//! A built-in component's name is its `std::any::type_name`, which makes no stability guarantee
//! about its output; that is fine here and worth saying so nobody "fixes" it. Both sides of the
//! equality go through it in the **same compilation**, so a rustc rendering change moves them
//! together. And the one thing a rendering change could
//! plausibly break — two distinct compositions collapsing to the same string — is caught by the
//! `assert_ne!` arms below, which is the failure we would want: loud, and pointing at the reporter
//! having stopped discriminating rather than at a carry that moved.

use crate::common;

use common::fixture;
use einheit::lp::simplex::{DualPhase1Mode, EdgeWeightMode, Options, carry_composition, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;

/// The smallest real Netlib LP — enough to drive a full solve through component resolution without
/// spending wall on a gate that is about *identity*, not numbers.
fn afiro() -> einheit::model::Model {
    parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse")
}

/// **The pin.** A default solve must run the composition [`carry_composition`] names.
///
/// If this fails, the compiled default composition and the written-down carry have diverged. That is
/// either an accident (fix the code) or a promotion (update the pin in the promoting PR) — never
/// something to paper over by loosening the assertion.
#[test]
fn default_options_run_the_pinned_carry_composition() {
    let sol = solve(&afiro(), &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "afiro must solve to optimality"
    );
    assert_eq!(
        sol.composition,
        carry_composition(),
        "the compiled default composition has diverged from the pinned carry.\n  \
         ran:    {}\n  pinned: {}\n\
         If this is a deliberate promotion, update `carry_composition` in the same PR as the default \
         it promotes.",
        sol.composition,
        carry_composition(),
    );
}

/// **Non-vacuity — the pricer axis.** Flipping the edge-weight selector off the carry must move the
/// reported composition; otherwise the reporter is a constant and the pin above is worthless.
#[test]
fn a_non_carry_pricer_reports_a_different_composition() {
    let sol = solve(
        &afiro(),
        &Options {
            edge_weight: EdgeWeightMode::DualDantzig,
            ..Options::default()
        },
    );
    assert_eq!(sol.status, Status::Optimal);
    assert_ne!(
        sol.composition,
        carry_composition(),
        "swapping the dual pricer left the reported composition unchanged — the reporter is not \
         reading the executed components"
    );
}

/// **Non-vacuity — the phase-1 axis.** A second, independent selector, so the pin cannot be green
/// because only one of the three dual axes happens to be wired through.
#[test]
fn a_non_carry_phase1_reports_a_different_composition() {
    let sol = solve(
        &afiro(),
        &Options {
            dual_phase1: DualPhase1Mode::CostShift,
            ..Options::default()
        },
    );
    assert_eq!(sol.status, Status::Optimal);
    assert_ne!(
        sol.composition,
        carry_composition(),
        "swapping dual phase 1 left the reported composition unchanged"
    );
}

/// The reported composition must actually **name** its strategies — a pin against an empty or
/// placeholder string would compare equal to itself and assert nothing.
#[test]
fn the_pinned_composition_names_the_carry_strategies() {
    let pinned = carry_composition();
    for expected in [
        "SparseLu",
        "Devex",
        "Harris",
        "Serial",
        "DualSteepestEdge",
        // ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen)) promoted the movability screen, so the carry's dual ratio test is the
        // screened arm. Note this string is NOT a superstring of `DualBfrtRatio` — the pin caught
        // the promotion rather than sliding past it.
        "DualBfrtScreenedRatio",
        "BoundFlipPhase1",
    ] {
        assert!(
            pinned.contains(expected),
            "the pinned carry composition does not mention `{expected}`: {pinned}"
        );
    }
}
