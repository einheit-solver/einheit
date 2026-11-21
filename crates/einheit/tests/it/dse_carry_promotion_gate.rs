//! **The DSE-carry-promotion same-optimum gate.**
//!
//! The compiled default `Options` moved from the primal driver to the dual + steepest-edge +
//! bound-flip-phase-1 + cheaper-smart-refresh arm (a verified wall win over the primal carry). That
//! flip is **non-bit-identical** — it changes the driver, the pricing rule, and the pivot path
//! entirely — so the exact-`==` reachable-set gate does not apply. The correctness contract is the
//! **same-optimum oracle** (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is
//! feasible and its objective equals the proven optimum within tolerances.) and
//! REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode —
//! timing, search path, and which optimal solution is returned may vary run to run, but the
//! reported optimal objective value is always the true optimum.)): the reported optimum is a
//! property of the *instance*, not the run, so the new default may take a wholly different path and
//! land a different optimal vertex, but it MUST reach the **same objective** as the trusted primal
//! oracle and a feasible, objective-consistent point.
//!
//! - **Oracle** = the **primal driver** (`Driver::Primal` + `DualDantzig`) — the previous compiled
//!   default, the trusted answer.
//! - **Challenger** = `Options::default()` — i.e. whatever the carry currently is (since the
//!   promotion, the dual+DSE+smart-refresh arm). Asserting against `Options::default()` rather than
//!   a hard-coded arm means this gate keeps guarding the carry through any *future* default flip
//!   too.
//!
//! Both arms run **presolve off** so the gate exercises the raw solver (presolve is a separate,
//! independently-gated transform). The hard-tier Netlib instances (greenbea/25fv47/degen3) are
//! `#[ignore]`d — they are minutes-long and run in the nightly `--run-ignored` job — but greenbea
//! is the load-bearing one: it *regresses* on wall under DSE (the 1.42× weight-accuracy ceiling)
//! yet MUST still reach the published optimum. This gate is the correctness half of the promotion;
//! the wall verdict is perf's Gate-A broad-9 ABBA.

use crate::common;

use common::{FeasBand, assert_same_optimum, fixture};
use einheit::lp::simplex::{Driver, EdgeWeightMode, Options, PresolveMode, solve};
use einheit::model::mps::parse_mps;

/// The trusted oracle: the **primal driver** with presolve off — the compiled default before the
/// promotion.
fn primal_oracle(lp: &einheit::model::Model) -> einheit::lp::solution::Solution {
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

/// The challenger: the **current compiled carry** (`Options::default()`) with presolve off. Since
/// the promotion this is the dual+DSE+smart-refresh arm; pinning it to `default()` keeps the gate
/// honest across future flips.
fn carry_challenger(lp: &einheit::model::Model) -> einheit::lp::solution::Solution {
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
    // Non-vacuity: the comparison only means something while the carry runs a different
    // composition from the primal oracle. Were the default to collapse onto the oracle's
    // components, the same-optimum check below would compare a run against itself.
    assert_ne!(
        oracle.composition, challenger.composition,
        "{name}: the carry ran the primal oracle's own composition — the same-optimum arm is vacuous"
    );
    assert_same_optimum(name, &lp, &oracle, &challenger, band);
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

// --- Hard tier: minutes-long, run by the nightly `--run-ignored` same-optimum job. ---
// greenbea is the load-bearing case: the new DSE carry regresses its WALL (the 1.42× ceiling) but
// MUST still land the published optimum — the deliberate trade the promotion banks (degen3/25fv47
// carry the broad-9). A FAIL here means the promotion changed the *answer*, which blocks the merge
// outright.

#[test]
#[ignore = "hard-tier Netlib: minutes-long, runs in the nightly --run-ignored job"]
fn carry_matches_primal_25fv47() {
    gate("25fv47", "25fv47.mps", FeasBand::Relative);
}

#[test]
#[ignore = "hard-tier Netlib: minutes-long, runs in the nightly --run-ignored job"]
fn carry_matches_primal_degen3() {
    gate("degen3", "degen3.mps", FeasBand::Relative);
}

#[test]
#[ignore = "hard-tier Netlib: minutes-long, runs in the nightly --run-ignored job"]
fn carry_matches_primal_greenbea() {
    gate("greenbea", "greenbea.mps", FeasBand::Relative);
}
