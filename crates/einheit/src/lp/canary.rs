//! **Firing canaries** — process-wide counters that prove a *default-off* code path actually ran
//! (or actually did not) during a test, without inspecting log text.
//!
//! A variant that ships default-off needs two things certified, and they are different claims:
//! byte-identity (its output matches the default) and **non-vacuity** (it was reached at all). The
//! second is the one that rots silently: a selector typo, a stale binary, or a test filter that
//! matches nothing all produce a green run in which the variant never executed, and the
//! byte-identity assertions pass because there was nothing to disagree with. A canary makes that
//! observable — the test asserts the counter moved when the variant is selected and did **not**
//! move when it is not, so both halves of the claim have teeth.
//!
//! **Measurement only, so it is gated.** Per the instrumentation rule this whole module lives behind
//! `#[cfg(feature = "stats")]`: a default release build contains neither the counters nor the
//! `fetch_add`s that feed them. The counters sit on cold paths (a from-scratch INVERT happens once
//! per refactorize, never per pivot), so the gate is about keeping the release binary honest rather
//! than about saving cycles.
//!
//! Read a counter with its accessor; counters are monotonic for the life of the process, so a test
//! takes a **delta** around the work it wants to attribute rather than expecting to start from zero.
// A variant that ships default-off needs two things certified, and they are different claims:
// byte-identity (its output matches the carry) and **non-vacuity** (it was reached at all). The
// second is the one that rots silently: a selector typo, a stale binary, or a test filter that
// matches nothing all produce a green run in which the variant never executed, and the byte-identity
// assertions pass because there was nothing to disagree with. A canary makes that observable —
// the cert asserts the counter moved in the arm that selects the variant and did **not** move in the
// arm that does not, so both halves of the claim have teeth.

use std::sync::atomic::{AtomicU64, Ordering};

/// Times the flat-CSC INVERT kernel has factorized a basis from scratch.
static FLAT_CSC_INVERTS: AtomicU64 = AtomicU64::new(0);

/// Record one flat-CSC from-scratch INVERT. Called at the top of `flat_csc_invert`.
#[inline]
pub(crate) fn record_flat_csc_invert() {
    FLAT_CSC_INVERTS.fetch_add(1, Ordering::Relaxed);
}

/// How many times the flat-CSC INVERT kernel has run in this process.
///
/// The firing counter for the two-kernel test: under `EINHEIT_FACTORIZE=flat_csc` a real solve must
/// move this, and under the Markowitz kernel it must not move at all.
// The non-vacuity observable for the two-arm cert: under `EINHEIT_FACTORIZE=flat_csc` a real
// solve must move this, and under the shipped Markowitz carry it must not move at all.
pub fn flat_csc_inverts() -> u64 {
    FLAT_CSC_INVERTS.load(Ordering::Relaxed)
}

/// Times the peel+bump INVERT kernel has factorized a basis from scratch.
static BUMP_INVERTS: AtomicU64 = AtomicU64::new(0);

/// Record one peel+bump from-scratch INVERT. Called at the top of `BumpInvert::invert`.
#[inline]
pub(crate) fn record_bump_invert() {
    BUMP_INVERTS.fetch_add(1, Ordering::Relaxed);
}

/// How many times the peel+bump INVERT kernel has run in this process.
///
/// The firing counter for the two-kernel test: under `EINHEIT_FACTORIZE=bump` a real solve must
/// move this, and under the Markowitz kernel it must not move at all.
// The non-vacuity observable for the two-arm cert: under `EINHEIT_FACTORIZE=bump` a real
// solve must move this, and under the shipped Markowitz carry it must not move at all.
pub fn bump_inverts() -> u64 {
    BUMP_INVERTS.load(Ordering::Relaxed)
}
