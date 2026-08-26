//! **The final feasibility audit — `Optimal` is a claim about the returned point (#1710).**
//!
//! On Mészáros `misc/dano3mip` (presolve off) the shipped dual carry declared `Optimal 289.5746`
//! where HiGHS, CLP, GLOP and SoPlex read `576.2316` on the same file. The returned point violated
//! 664 rows and 763 column bounds: two #322 singular-basis repairs on the bound-flip handoff had
//! moved the vertex, and the primal cleanup — whose contract is a primal-feasible basis — priced
//! on regardless and concluded. Two fixes: the loops re-establish primal feasibility after a
//! repair (the dual at the true costs on the handoff path; primal phase 1 inside the primal loop),
//! and `finish` audits every `Optimal` point against the model — every column and every row at
//! the engine tolerance — downgrading a violating point to `IterationLimit` /
//! `StopReason::InfeasiblePoint` rather than lying.
//!
//! * **OPA-1** ([`dano3mip_never_returns_optimal_on_an_infeasible_point`], slow, `#[ignore]`):
//!   the reproducer — an `Optimal` must be the field's 576.2316 with a feasible point; any other
//!   outcome must not be `Optimal`.
//! * **OPA-2** ([`the_audit_reason_is_wired`]): the new stop reason has its wire name and
//!   description.
//! * **OPA-3** ([`pilot87_returns_the_point_the_audit_certified`], slow, `#[ignore]`): **#1738 —
//!   the point you audit must be the point you return.** The finish block resyncs, twice-refines
//!   (#1677) and audits `core.x`; a later `recompute_basic_values()` in the `Optimal` return arm
//!   RESET the basic values to the raw factorization solve, discarding the refinement — so the
//!   certified point and the returned point differed by the factorization's backward error. On
//!   pilot87 (presolve on, 56 refactorizes, 7,722 appended updates) that error is a 9.05e-6
//!   activity on row `IEBFUF09` (bound 0) — audited feasible, returned infeasible, caught by the
//!   Circuit's external #1711 audit and never by our own. The pin drives the real failure path:
//!   the returned point must clear the ABSOLUTE 1e-6 band (the external audit's bar on this row —
//!   its bound is 0, so relative == absolute and the #33 large-magnitude caveat does not apply).

mod common;

use common::cache_dirs;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Status, StopReason};

/// **OPA-1.** dano3mip, presolve off, the shipped dual carry. ~10 minutes.
#[test]
#[ignore = "slow (dano3mip, ~10 min); --run-ignored lane"]
fn dano3mip_never_returns_optimal_on_an_infeasible_point() {
    let path = cache_dirs("meszaros")
        .into_iter()
        .map(|d| d.join("misc/dano3mip.mps"))
        .find(|p| p.exists());
    let Some(path) = path else {
        panic!(
            "misc/dano3mip.mps not found in the test instance cache — run `cargo run -p \
             einheit-lp --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            max_iters: 2_000_000,
            ..Options::default()
        },
    );
    if sol.status == Status::Optimal {
        assert!(
            (sol.objective - 576.231_620_27).abs() <= 1e-6 * 576.23,
            "an Optimal on dano3mip must be the field's 576.2316, got {}",
            sol.objective
        );
        common::assert_feasible_and_consistent_rel(&lp, &sol);
    } else {
        // Honest non-optimal outcomes are allowed here (the cell is hard); a lie is not.
        assert_ne!(
            sol.stop_reason,
            StopReason::Concluded,
            "a non-Optimal status must carry a reason"
        );
    }
}

/// **OPA-2.** The audit's stop reason is on the wire.
#[test]
fn the_audit_reason_is_wired() {
    assert_eq!(StopReason::InfeasiblePoint.as_str(), "infeasible_point");
    assert!(
        StopReason::InfeasiblePoint
            .describe()
            .contains("feasibility audit")
    );
}

/// **OPA-3 (#1738).** pilot87, presolve on, the shipped carry: the returned point IS the audited
/// point. ~5 s release; minutes in debug.
#[test]
#[ignore = "slow (pilot87, ~5 s release); --run-ignored lane"]
fn pilot87_returns_the_point_the_audit_certified() {
    let path = cache_dirs("netlib")
        .into_iter()
        .map(|d| d.join("pilot87.mps"))
        .find(|p| p.exists());
    let Some(path) = path else {
        panic!(
            "pilot87.mps not found in the test instance cache — run `cargo run -p einheit-lp \
             --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::On,
            ..Options::default()
        },
    );
    assert_eq!(sol.status, Status::Optimal, "pilot87 converges since #1704");
    // The published reference, at the oracle's own bar (never widened — #1677).
    let reference = 301.710_347_333_107_45;
    assert!(
        (sol.objective - reference).abs() <= 1e-6 * reference.abs(),
        "objective {} not within 1e-6 relative of the reference {reference}",
        sol.objective
    );
    // The returned point clears the ABSOLUTE band. This is the assertion that fails without the
    // #1738 fix: the post-audit recompute handed back a point violating IEBFUF09 (bound 0) by
    // 9.05e-6, while the refined point the audit certified sits at ~4e-12. An absolute band is
    // correct here precisely because the violated row's bound is 0 — the external #1711 audit
    // scales by max(1, |bound|), which is 1.
    common::assert_feasible_and_consistent(&lp, &sol);
}

/// **OPA-4 (#1768).** sierra, presolve on, the shipped carry: the reduced model is NOT a
/// relaxation. With `ImpliedLayer::Admit` shipped (ADR 0057, reverted same day) the admission
/// dropped binding structure and the solve returned 12,495,559.50 against the published
/// 15,394,362.18 — a super-optimal objective off a point violating 35 column bounds (worst
/// 3.8e3, the #1711 audit's read). This pins the shipped default at the published optimum with
/// a feasible point; it fails on the `8a0a9fbe` Admit default and passes with the layer off.
#[test]
#[ignore = "slow (sierra, Netlib cache); --run-ignored lane"]
fn sierra_reaches_the_published_optimum_on_a_feasible_point() {
    let path = cache_dirs("netlib")
        .into_iter()
        .map(|d| d.join("sierra.mps"))
        .find(|p| p.exists());
    let Some(path) = path else {
        panic!(
            "sierra.mps not found in the test instance cache — run `cargo run -p einheit-lp \
             --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::On,
            ..Options::default()
        },
    );
    assert_eq!(
        sol.status,
        Status::Optimal,
        "sierra is Optimal on every backend"
    );
    let reference = 15_394_362.183_631_9;
    assert!(
        (sol.objective - reference).abs() <= 1e-6 * reference.abs(),
        "objective {} not within 1e-6 relative of the published {reference} — a smaller value \
         means presolve relaxed the model (#1768's signature)",
        sol.objective
    );
    common::assert_feasible_and_consistent(&lp, &sol);
}
