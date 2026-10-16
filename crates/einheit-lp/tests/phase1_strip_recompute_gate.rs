//! **Phase 1 recomputes its reduced costs after it strips — correctness gate.**
//!
//! [`Options::phase1_strip_recompute`] (setting `lp.simplex.method.dual.phase1.strip_recompute`) marks the
//! maintained reduced costs stale when the bound-flip phase 1 strips a cost shift while they are
//! marked valid, so the loop that re-enters next (the following round, or the true-bounds phase 2
//! after an unperturbed handoff) recomputes them from scratch instead of pricing on the reduced
//! costs of the costs before the strip. It changes the pivot path wherever that event occurs and
//! must not change the answer, so this is a same-optimum gate, not a byte-identity one.
//!
//! * **PSR-1** ([`the_lever_is_off_by_default_and_fires_where_the_event_occurs`]): the compiled
//!   default is off, and on `degen3` with presolve off, where the carry's handoff phase 2 starts on
//!   stale reduced costs, the lever fires. Without the second half the first would stay green
//!   through a default flip.
//! * **PSR-2** ([`same_optimum_presolve_off`], [`same_optimum_presolve_on`]): lever on and off
//!   reach the same optimum at a feasible point on the roster, in both presolve views.
//! * **PSR-3** ([`the_carry_prices_on_stale_reduced_costs_and_the_lever_never_does`]): the
//!   mechanism. On `degen3` and `greenbea` with presolve off the carry starts a loop on reduced
//!   costs that predate a strip and recomputes nothing; with the lever on, no loop starts on stale
//!   reduced costs and the lever recomputed.
//! * **PSR-4** ([`pilot87_presolve_off_reaches_the_reference_with_the_lever`], slow, `#[ignore]`):
//!   pilot87 with presolve off, the cell on which the stale reduced costs were first measured,
//!   reaches the reference optimum within 1e-6 relative with the lever on, and the lever fires.

mod common;

use common::{FeasBand, assert_same_optimum, find_in_cache, fixture};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

fn load(name: &str) -> Lp {
    parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"))
}

fn arm(lp: &Lp, presolve: PresolveMode, lever: bool) -> Solution {
    solve(
        lp,
        &Options {
            presolve,
            phase1_strip_recompute: lever,
            ..Options::default()
        },
    )
}

/// The roster: the small Netlib fixtures and the committed node roots. `Relative` for the
/// large-magnitude and badly conditioned ones, whose row activities run to 1e4.
const ROSTER: &[(&str, FeasBand)] = &[
    ("afiro.mps", FeasBand::Absolute),
    ("adlittle.mps", FeasBand::Relative),
    ("25fv47.mps", FeasBand::Relative),
    ("degen3.mps", FeasBand::Relative),
    ("80bau3b.mps", FeasBand::Relative),
    ("node-lp-root-sct2.mps", FeasBand::Relative),
    ("node-lp-mcsched-s0-d10.mps", FeasBand::Relative),
];

fn same_optimum(presolve: PresolveMode, extra: &[(&str, FeasBand)]) {
    for &(name, band) in ROSTER.iter().chain(extra) {
        let lp = load(name);
        let carry = arm(&lp, presolve, false);
        assert_eq!(
            carry.status,
            Status::Optimal,
            "{name} ({presolve:?}): the carry must solve"
        );
        let lever = arm(&lp, presolve, true);
        assert_same_optimum(&format!("{name} ({presolve:?})"), &lp, &carry, &lever, band);
    }
}

/// **PSR-1.**
#[test]
fn the_lever_is_off_by_default_and_fires_where_the_event_occurs() {
    assert!(
        !Options::default().phase1_strip_recompute,
        "phase 1's strip recompute is off in the carry until it wins the ship-gate"
    );
    let lp = load("degen3.mps");
    let on = arm(&lp, PresolveMode::Off, true);
    assert!(
        on.dual_phase1_strip_recomputes > 0,
        "degen3 (presolve off) must be a fixture the lever acts on, or the default pin above is \
         itself vacuous"
    );
}

/// **PSR-2, presolve off** (the engine view; greenbea carries the event here).
#[test]
fn same_optimum_presolve_off() {
    same_optimum(PresolveMode::Off, &[("greenbea.mps", FeasBand::Relative)]);
}

/// **PSR-2, presolve on.**
#[test]
fn same_optimum_presolve_on() {
    same_optimum(PresolveMode::On, &[]);
}

/// **PSR-3.** Measured with the carry: on each of these the handoff's phase 2 starts once on
/// reduced costs computed before phase 1's last strip changed the costs.
#[test]
fn the_carry_prices_on_stale_reduced_costs_and_the_lever_never_does() {
    for name in ["degen3.mps", "greenbea.mps"] {
        let lp = load(name);
        let carry = arm(&lp, PresolveMode::Off, false);
        assert!(
            carry.dual_phase1_stale_entries > 0,
            "{name} (presolve off): the carry must start a loop on stale reduced costs here, or \
             this arm tests nothing"
        );
        assert_eq!(
            carry.dual_phase1_strip_recomputes, 0,
            "{name} (presolve off): the carry never recomputes after the strip"
        );
        let lever = arm(&lp, PresolveMode::Off, true);
        assert_eq!(
            lever.dual_phase1_stale_entries, 0,
            "{name} (presolve off): with the lever on, no phase-1 round or handoff phase 2 may \
             start on reduced costs that predate a strip"
        );
        assert!(
            lever.dual_phase1_strip_recomputes > 0,
            "{name} (presolve off): the lever must have recomputed"
        );
    }
}

/// **PSR-4.** The reference is the one `dual_tolerance_reach_gate` pins.
#[test]
#[ignore = "slow cache-resident Netlib LP (pilot87); nightly --run-ignored all"]
fn pilot87_presolve_off_reaches_the_reference_with_the_lever() {
    const REFERENCE: f64 = 301.710_347_333_107_45;
    let Some(path) = find_in_cache("netlib", "pilot87.mps") else {
        panic!(
            "pilot87.mps not found in the test instance cache — run `cargo run -p einheit-lp \
             --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read pilot87")).expect("parse");
    let sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            phase1_strip_recompute: true,
            max_iters: 300_000,
            ..Options::default()
        },
    );
    assert_eq!(
        sol.status,
        Status::Optimal,
        "pilot87 (presolve off) must converge"
    );
    let rel = (sol.objective - REFERENCE).abs() / REFERENCE;
    assert!(
        rel <= 1e-6,
        "pilot87 (presolve off): objective {} is {rel:.2e} relative from the reference",
        sol.objective
    );
    assert!(
        sol.dual_phase1_strip_recomputes > 0,
        "pilot87 (presolve off) is the cell the stale reduced costs were measured on; the lever \
         must fire there"
    );
}
