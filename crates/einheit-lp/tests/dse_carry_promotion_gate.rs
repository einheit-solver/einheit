//! **The #16 DSE-carry-promotion same-optimum gate.**
//!
//! Task #16 (user-approved) flips the compiled default `Options` from the primal driver to the
//! dual + steepest-edge + bound-flip-phase-1 + cheaper-#22 smart-refresh arm (the
//! [[2026-06-14-cheaper-dse-22-396]] verified win). That flip is **non-bit-identical** — it changes
//! the driver, the pricing rule, and the pivot path entirely — so the #482 exact-`==` reachable-set
//! gate does not apply. The correctness contract is the [[methodology]] **same-optimum oracle**
//! (REQ-CORRECT-01/05): the reported optimum is a property of the *instance*, not the run, so the new
//! default may take a wholly different path and land a different optimal vertex, but it MUST reach the
//! **same objective** as the trusted primal oracle and a feasible, objective-consistent point.
//!
//! - **Oracle** = the **primal driver** (`Driver::Primal` + `DualDantzig`) — the previous compiled
//!   default, the trusted answer.
//! - **Challenger** = `Options::default()` — i.e. whatever the carry currently is (post-#16, the
//!   dual+DSE+#22 arm). Asserting against `Options::default()` rather than a hard-coded arm means this
//!   gate keeps guarding the carry through any *future* default flip too.
//!
//! Both arms run **presolve off** so the gate exercises the raw solver (presolve is a separate,
//! independently-gated transform). The hard-tier Netlib instances (greenbea/25fv47/degen3) are
//! `#[ignore]`d — they are minutes-long and run in the nightly `--run-ignored` job (#521) — but
//! greenbea is the load-bearing one: it *regresses* on wall under DSE (the 1.42× weight-accuracy
//! ceiling, [[2026-06-10-dse-greenbea-ceiling]]) yet MUST still reach the published optimum. This gate
//! is the correctness half of the promotion; the wall verdict is perf's Gate-A broad-9 ABBA.

mod common;

use common::{FeasBand, assert_same_optimum, fixture};
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Driver, DualPhase1Mode, EdgeWeightMode, Options, PresolveMode, solve};

/// The trusted oracle: the **primal driver** with presolve off — the compiled default before #16.
fn primal_oracle(lp: &einheit_lp::model::Lp) -> einheit_lp::solution::Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Primal,
            edge_weight: EdgeWeightMode::DualDantzig,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// The challenger: the **current compiled carry** (`Options::default()`) with presolve off. Post-#16
/// this is the dual+DSE+#22 arm; pinning it to `default()` keeps the gate honest across future flips.
fn carry_challenger(lp: &einheit_lp::model::Lp) -> einheit_lp::solution::Solution {
    solve(
        lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// Gate one Netlib fixture: the primal oracle and the current carry must reach the same optimum.
#[track_caller]
fn gate(name: &str, fixture_file: &str, band: FeasBand) {
    let lp = parse_mps(&fixture(fixture_file)).unwrap_or_else(|e| panic!("{fixture_file}: {e}"));
    let oracle = primal_oracle(&lp);
    let challenger = carry_challenger(&lp);
    assert_same_optimum(name, &lp, &oracle, &challenger, band);
}

// --- CARRY-1: the carry-identity stamp — what keeps every same-optimum arm below NON-vacuous. ---

/// **CARRY-1 — the #16 carry-identity stamp (#558).** The `carry_matches_primal_*` arms compare the
/// **primal oracle** against the **challenger** = `Options::default()`. That comparison only *means*
/// something while `Options::default()` is a **genuinely different** driver from the primal oracle — the
/// dual + steepest-edge + bound-flip arm the #16 promotion installed. If a careless future edit ever
/// reverts `Options::default().driver` back to `Primal` (or flips `edge_weight` off `DualSteepestEdge`,
/// or `dual_phase1` off `BoundFlip`), the oracle and the challenger collapse onto the **same** primal
/// execution: `assert_same_optimum` then compares a run against *itself*, passes trivially, and every
/// `carry_matches_primal_*` arm goes **silently vacuous** — guarding nothing while the shipped carry has
/// regressed to the 9.01×-HiGHS primal. This is exactly the [[default-flip-drift-trap-16]] failure mode.
///
/// This arm is the **test-layer identity stamp** that forbids that: it pins the load-bearing `Options::
/// default()` carry fields to the #16 values, so a driver/pricing/phase-1 revert fails **loudly and
/// deterministically here** (a one-line assert) instead of slipping through as a quietly-passing
/// same-optimum gate. It mirrors `dse_weight_rot_gate`'s ROT-2 `is_on_by_default` guard — ROT-2 already
/// pins the `dual_dse_smart_refresh` sub-flag; this pins the driver/edge-weight/phase-1 trio that ROT-2
/// does **not** cover (a revert of those alone would slip past ROT-2). The choice stays pluggable
/// (ADR 0002): this asserts only the **compiled default**, never that `solve_with*`/the CLI can't select
/// another arm.
#[test]
fn carry_default_is_the_dual_dse_arm() {
    let d = Options::default();
    assert_eq!(
        d.driver,
        Driver::Dual,
        "the #16 carry must run the DUAL driver by default — a revert to Primal would make every \
         `carry_matches_primal_*` arm vacuous (oracle == challenger) AND regress the shipped solve to \
         the 9.01×-HiGHS primal (default-flip-drift-trap-16)",
    );
    assert_eq!(
        d.edge_weight,
        EdgeWeightMode::DualSteepestEdge,
        "the #16 carry must price with dual STEEPEST-EDGE by default — Dantzig is the pre-#16 spine, \
         and a revert would silently change the carry's pivot path",
    );
    assert_eq!(
        d.dual_phase1,
        DualPhase1Mode::BoundFlip,
        "the #16 carry must use BOUND-FLIP dual phase-1 by default (#267) — CostShift is the pre-#16 \
         spine",
    );
    assert!(
        d.dual.dse.smart_refresh,
        "the #16 carry must keep the #22 DSE weight-rot guard ON by default (also pinned by \
         `dse_weight_rot_gate::rot_smart_refresh_is_on_by_default` — pinned here too so the whole carry \
         identity lives in one stamp)",
    );
    // #513/#562 promotion: dual positive-edge is now part of the carry identity (verified 0.855× broad-9
    // wall win). A silent un-arming (revert to false) must fail the carry-identity stamp here — same
    // drift-trap discipline that motivated CARRY-1.
    assert!(
        d.dual.positive_edge.enabled,
        "the carry must keep #513 dual positive-edge ON by default since the #562 promotion — a revert \
         to false silently drops a verified wall win from the shipped solve (default-flip-drift-trap-16)",
    );
    // The promotion ships at the VERIFIED psi, set EXPLICITLY to `Some(0.5)` in Options::default()
    // (#562, per the lead — explicit-for-the-record rather than None→const): 0.5 is the rule's reference value and the
    // band the 0.855× win was measured at. The psi sweep (#11) is a DEFERRED post-promotion optimization,
    // not a prerequisite; if it ever pins a different band, that psi-bump PR updates the default AND this
    // stamp together. Pinning `Some(0.5)` means a silent psi drift off the verified default also fails.
    assert_eq!(
        d.dual.positive_edge.psi,
        Some(0.5),
        "the carry's #513 positive-edge psi must stay at the verified Some(0.5) (the rule's reference value, the band the \
         0.855× broad-9 win was measured at) — a drift here silently changes the carry's pricing \
         aggressiveness off the verified config (#562; psi sweep #11 is a deferred follow-up, not this)",
    );
    // #140/#582 promotion: the BFRT long-step bound-flipping dual ratio test is now part of the carry
    // identity (verified ~5.9% broad-9 wall win, within-run B/A SGM 0.9415, all-9 Optimal). Shipped
    // UNGATED — the boxed-fraction auto-gate was falsified by measurement (BFRT wins biggest on 0%-boxed
    // instances). A silent un-arming (revert to false) must fail the carry-identity stamp here, the same
    // drift-trap discipline as the PE assertion above.
    assert!(
        d.dual.ratio.bound_flip,
        "the carry must keep #140 BFRT (bound-flip long-step ratio test) ON by default since the #582 \
         promotion — a revert to false silently drops a verified ~5.9% wall win from the shipped solve \
         (default-flip-drift-trap-16)",
    );
}

// --- Fast tier: runs in the default `cargo test`. ---

#[test]
fn carry_matches_primal_afiro() {
    gate("afiro", "afiro.mps", FeasBand::Absolute);
}

#[test]
fn carry_matches_primal_adlittle() {
    gate("adlittle", "adlittle.mps", FeasBand::Relative);
}

// --- Hard tier: minutes-long, run by the nightly `--run-ignored` same-optimum job (#521). ---
// greenbea is the load-bearing case: the new DSE carry regresses its WALL (the 1.42× ceiling) but
// MUST still land the published optimum — the deliberate trade #16 banks (degen3/25fv47 carry the
// broad-9). A FAIL here means the promotion changed the *answer*, which blocks the merge outright.

#[test]
#[ignore = "hard-tier Netlib: minutes-long, runs in the nightly --run-ignored job (#521)"]
fn carry_matches_primal_25fv47() {
    gate("25fv47", "25fv47.mps", FeasBand::Relative);
}

#[test]
#[ignore = "hard-tier Netlib: minutes-long, runs in the nightly --run-ignored job (#521)"]
fn carry_matches_primal_degen3() {
    gate("degen3", "degen3.mps", FeasBand::Relative);
}

#[test]
#[ignore = "hard-tier Netlib: minutes-long, runs in the nightly --run-ignored job (#521)"]
fn carry_matches_primal_greenbea() {
    gate("greenbea", "greenbea.mps", FeasBand::Relative);
}
