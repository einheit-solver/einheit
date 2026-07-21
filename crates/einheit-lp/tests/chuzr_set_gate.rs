//! **#1163 index-driven dual CHUZR — correctness gate.** With [`Options::chuzr_set`] on, the
//! dual leaving-row choice scans a maintained candidate set (superset of the infeasible rows,
//! ascending, compacted in place) instead of sweeping all `m` rows. The lever's whole claim is
//! **byte-identity**: members re-check the sweep's exact predicate on the same floats in the same
//! ascending order, so the candidate sequence — and the strict-`>` argmax pick — is identical.
//! The gate therefore asserts **bit-equality** (objective bits, iteration counts, refactorize
//! counts), not merely same-optimum; any divergence means the set missed or reordered a
//! candidate, which the debug-build superset differential (inside `dual_choose_leaving`) pins to
//! the exact step across the whole suite.
//!
//! Non-vacuity is the guard-only counter [`Solution::chuzr_set_scans`] (`on > 0 && off == 0`) —
//! a bit-equal pass with the lever silently unrouted would be two identical carries agreeing.
//! Wall says nothing here — the Sprint ABBA lives in the `chuzr-infeasible-set-1163` experiment.

mod common;

use common::fixture;
use einheit_lp::model::Lp;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};

/// Solve with the CHUZR set on/off (presolve off so the roster models are solved as-is).
fn solve_arm(lp: &Lp, set: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        chuzr_set: set,
        ..Options::default()
    };
    solve(lp, &opts)
}

#[track_caller]
fn assert_bit_identical(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert_eq!(
        carry.objective.to_bits(),
        lever.objective.to_bits(),
        "{name}: objective bits diverged — the set arm picked a different leaving row"
    );
    assert_eq!(
        carry.iters, lever.iters,
        "{name}: iteration counts diverged"
    );
    assert_eq!(
        carry.refactorizes, lever.refactorizes,
        "{name}: refactorize counts diverged"
    );
    for (i, (a, b)) in carry.x.iter().zip(&lever.x).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: x[{i}] diverged bitwise");
    }
}

/// **Byte-identity + non-vacuity, fast roster.** The set arm must reproduce the carry to the bit
/// AND have genuinely scanned through the set (the guard-only counter).
#[test]
fn chuzr_set_is_bit_identical_on_the_fast_roster() {
    let mut fired_somewhere = false;
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let carry = solve_arm(&lp, false);
        let lever = solve_arm(&lp, true);
        assert_bit_identical(name, &carry, &lever);
        assert_eq!(
            carry.chuzr_set_scans, 0,
            "{name}: the carry must never run the set arm"
        );
        fired_somewhere |= lever.chuzr_set_scans > 0;
    }
    assert!(
        fired_somewhere,
        "the set arm never fired across the roster — the bit-equality pass is vacuous \
         (two identical carries agreeing)"
    );
}

/// **Default pin.** The no-flag default is the sweep carry — bit-identical to an explicit
/// `chuzr_set: false` — so a silent re-default cannot make an ABBA's two arms the same lever.
#[test]
fn no_flag_default_is_the_sweep_carry() {
    assert!(
        !Options::default().chuzr_set,
        "#1163: the CHUZR set must stay a default-off opt-in until the ABBA verifies"
    );
    let lp = parse_mps(&fixture("adlittle.mps")).expect("parse fixture");
    let default_arm = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    assert_eq!(default_arm.chuzr_set_scans, 0);
    let explicit_off = solve_arm(&lp, false);
    assert_bit_identical("adlittle-default", &default_arm, &explicit_off);
}

/// **Hard tier** — long solves with refactorizes, phase-1 bound flips, DSE re-chooses, BFRT
/// folds, and taboo traffic all exercising the maintenance sites; the debug superset
/// differential runs after every set-arm scan. Slow large Netlib solves; nightly
/// `--run-ignored all`.
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn chuzr_set_holds_bit_identity_at_scale() {
    for name in ["greenbea.mps", "25fv47.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let carry = solve_arm(&lp, false);
        let lever = solve_arm(&lp, true);
        assert_eq!(lever.status, Status::Optimal, "{name}");
        assert_bit_identical(name, &carry, &lever);
        assert!(
            lever.chuzr_set_scans > 0,
            "{name}: the set arm must have genuinely scanned"
        );
    }
}
