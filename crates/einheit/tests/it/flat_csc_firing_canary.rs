//! **The flat-CSC INVERT firing canary — the non-vacuity arm of the two-arm cert.**
//!
//! The [`diff_gate`](../src/basis/sparse_lu/flat_csc.rs) proves the flat kernel *computes* the same
//! factor arrays as the carry, and the [`refactor_behavior_identity`] gate proves a whole solve keeps
//! its golden fingerprint under either kernel. Neither proves the flat kernel was ever **reached**.
//! That gap is not hypothetical: a selector typo, a stale binary, or an arm that forgot to export
//! `EINHEIT_FACTORIZE` all yield a green "flat arm" in which the carry quietly did all the work — and
//! every byte-identity assertion passes, because there was nothing to disagree with.
//!
//! So this test asserts the thing those gates cannot: that a **real solve** moves the flat kernel's
//! invert counter when the kernel is selected, and moves it **not at all** when it is not. The
//! counter ([`einheit::lp::canary`]) is a public in-tree observable, so the cert stays re-runnable by
//! anyone later — unlike a throwaway `eprintln!` patch, which is a gate that has already rotted.
//!
//! **Both directions matter and they fail differently.** `> 0` in the flat arm catches "the lever
//! never fired". `== 0` in the default arm catches the more dangerous inverse — the shipped carry
//! silently routing into the challenger — which would make every "byte-identical to the carry"
//! measurement a comparison of the challenger against itself.
//!
//! **Feature-gated, like the counter it reads.** Measurement instrumentation must compile out of a
//! default release build, so both the counter and this test live behind `stats`; without the feature
//! this file compiles to nothing. Run it as: `cargo nextest run -p einheit -F stats
//! -E 'test(flat_csc_kernel)'`, once with `EINHEIT_FACTORIZE=flat_csc` and once without.
#![cfg(feature = "stats")]

use crate::common;

use einheit::lp::solution::Status;
use einheit::lp::{Devex, SparseLu, canary, simplex};
use einheit::model::mps::parse_mps;

/// Does the environment select the flat kernel? Mirrors `FactorizeBackend::from_env`'s accepted
/// spellings — deliberately duplicated rather than exported, so a silent change to the selector's
/// parsing shows up here as a failure instead of being masked by shared code.
fn flat_selected() -> bool {
    std::env::var("EINHEIT_FACTORIZE")
        .is_ok_and(|v| v.eq_ignore_ascii_case("flat_csc") || v.eq_ignore_ascii_case("flatcsc"))
}

/// Solve a fixture end to end and return how many flat-CSC from-scratch INVERTs it performed.
fn flat_inverts_during_a_solve(fixture: &str) -> u64 {
    let lp = parse_mps(&common::fixture(fixture)).expect("parse fixture");
    let m = lp.num_rows();
    let before = canary::flat_csc_inverts();
    let sol = simplex::solve_with_pricing(&lp, &Default::default(), SparseLu::new(m), Devex::new());
    // A solve that did not reach optimality may not have refactorized a representative number of
    // times; assert the premise so a broken solve cannot masquerade as a canary verdict.
    assert_eq!(
        sol.status,
        Status::Optimal,
        "{fixture}: the canary's premise failed — the solve itself did not reach Optimal"
    );
    assert!(
        sol.refactorizes > 0,
        "{fixture}: the solve performed no refactorize at all, so neither kernel could have run — \
         this fixture cannot discriminate the arms"
    );
    canary::flat_csc_inverts() - before
}

/// **The canary.** In the flat arm a real solve must factorize through the flat kernel; in the carry
/// arm it must never touch it.
///
/// Counts are asserted only as `> 0` / `== 0`, never as an exact number: the kernel is byte-identical
/// to the carry, so the refactorize *cadence* is the same in both arms, but pinning a literal here
/// would turn any future legitimate change to the refactorize trigger into a spurious cert failure.
#[test]
fn flat_csc_kernel_fires_exactly_when_selected() {
    // 25fv47 is large enough to refactorize many times over a solve, so the flat arm's `> 0` is a
    // substantive claim rather than a single incidental call.
    let fired = flat_inverts_during_a_solve("25fv47.mps");
    if flat_selected() {
        assert!(
            fired > 0,
            "EINHEIT_FACTORIZE selects the flat-CSC kernel, but a full 25fv47 solve ran ZERO flat \
             inverts — the flat arm of this cert is VACUOUS and proves nothing"
        );
    } else {
        assert_eq!(
            fired, 0,
            "no flat kernel is selected, yet a solve ran {fired} flat inverts — the shipped carry is \
             routing into the challenger, so every 'byte-identical to the carry' result is really \
             the challenger compared against itself"
        );
    }
}
