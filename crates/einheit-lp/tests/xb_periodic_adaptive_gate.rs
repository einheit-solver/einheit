//! **The adaptive periodic resync cadence** (`Options::xb_periodic_adaptive`) — the every-64
//! `x_B` refresh firing on the drift its last firing replaced, instead of unconditionally.
//!
//! The long-chain guard already fires on measured drift (ADR 0091 (the long-chain x_B guard fires on measured drift), `xb_adaptive_resync_gate`); the
//! periodic refresh is the last resync that fires whatever the model. Its census splits the corpus
//! the same way: on `degen3` every periodic firing replaces `5.3e-13` or less, on `greenbea` 29 of
//! 59 replace more than `1e-7` — and greenbea's family is exactly the material where the refresh
//! buys pivots (greenbeb takes 3.8× the iterations without it, the 2026-09-09 ill-conditioned
//! read). A cadence that reads the drift must back off on the first and hold on the second.
//!
//! * **PPA-1** ([`the_cadence_is_off_by_default_and_the_carry_skips_nothing`]): the compiled
//!   default is the unconditional refresh, and it passes over no period.
//! * **PPA-2** ([`a_quiet_model_backs_the_periodic_refresh_off`]): on `degen3` the armed cadence
//!   fires a small fraction of the carry's periodic count and reaches the same optimum.
//! * **PPA-3** ([`a_drifting_model_keeps_the_periodic_refresh_on`]): on `greenbea` and `25fv47` it
//!   does **not** back off — the complement without which PPA-2 would also pass on a cadence that
//!   simply stops firing, which is the `xb_resync_period = 0` arm the 2026-09-09 revert refused.
//! * **PPA-4** ([`the_two_cadences_are_independent`]): each flag moves only its own counter, so
//!   the periodic cadence can be measured against the shipped carry on its own and the long-chain
//!   one is not re-decided by an every-64 trigger.
//! * **PPA-5** ([`the_shared_overrides_reach_the_periodic_cadence`]): the quiet bar and the skip
//!   cap both change the periodic cadence's behaviour. Without this a wiring that read the
//!   constants for the long-chain run only would pass every other case in this file.

mod common;

use common::fixture;
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::mps::parse_mps;

/// Presolve off: the cadence is being measured on the raw model, and the reduced one is a
/// different conditioning problem.
fn opts(periodic: bool) -> Options {
    Options {
        presolve: PresolveMode::Off,
        xb_periodic_adaptive: periodic,
        ..Options::default()
    }
}

fn solve_fixture(name: &str, periodic: bool) -> Solution {
    let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let sol = solve(&lp, &opts(periodic));
    assert_eq!(sol.status, Status::Optimal, "{name} must solve to Optimal");
    sol
}

fn same_objective(a: &Solution, b: &Solution, name: &str) {
    assert!(
        (a.objective - b.objective).abs() <= 1e-6 * (1.0 + b.objective.abs()),
        "{name}: armed objective {} differs from the carry's {}",
        a.objective,
        b.objective
    );
}

/// **PPA-1.**
#[test]
fn the_cadence_is_off_by_default_and_the_carry_skips_nothing() {
    assert!(
        !Options::default().xb_periodic_adaptive,
        "the periodic refresh is unconditional in the carry until its Tempo ship-gate reads the \
         drift-gated form; `--set lp.simplex.resync.periodic_adaptive=true` is the race arm"
    );
    let carry = solve_fixture("degen3.mps", false);
    assert!(
        carry.xb_periodic_resyncs > 0,
        "vacuous fixture: the periodic refresh never fired, so neither arm below reads anything"
    );
    assert_eq!(
        carry.xb_periodic_skips, 0,
        "the unconditional carry passes over no period, by construction"
    );
}

/// **PPA-2.**
#[test]
fn a_quiet_model_backs_the_periodic_refresh_off() {
    let carry = solve_fixture("degen3.mps", false);
    let armed = solve_fixture("degen3.mps", true);

    assert!(
        armed.xb_periodic_skips > 0,
        "the cadence passed over nothing on a model whose periodic drift never reaches 1e-12 — it \
         is not reading the drift, and every wall read on it would be carry-vs-carry"
    );
    assert!(
        armed.xb_periodic_resyncs * 4 < carry.xb_periodic_resyncs,
        "on a quiet model the cadence must back off hard: {} periodic firings armed against {} \
         unconditional",
        armed.xb_periodic_resyncs,
        carry.xb_periodic_resyncs
    );
    same_objective(&armed, &carry, "degen3");
}

/// **PPA-3.** Two fixtures, because the claim is about a population and one cell is an anecdote:
/// `greenbea` is the ill-conditioned family the 2026-09-09 revert was taken on, `25fv47` the
/// long-chain gate's own loud model. Half the carry's count is a wide bar; the mechanism-off arm
/// (`xb_resync_period = 0`) sits at zero.
#[test]
fn a_drifting_model_keeps_the_periodic_refresh_on() {
    for name in ["greenbea.mps", "25fv47.mps"] {
        let carry = solve_fixture(name, false);
        let armed = solve_fixture(name, true);
        assert!(
            carry.xb_periodic_resyncs > 0,
            "vacuous fixture: the periodic refresh never fired on {name}"
        );
        assert!(
            armed.xb_periodic_resyncs * 2 >= carry.xb_periodic_resyncs,
            "{name}: the cadence backed off on a model whose periodic firings replace more than \
             the tolerance: {} firings armed against {} unconditional — a quiet-model win bought \
             here is bought by not looking, which is the arm the revert refused",
            armed.xb_periodic_resyncs,
            carry.xb_periodic_resyncs
        );
        same_objective(&armed, &carry, name);
    }
}

/// **PPA-4.** The long-chain run and the periodic run are separate state on purpose: a periodic
/// opportunity comes every 64 pivots and a long-chain one on every pivot of the window, so one
/// shared run would let the frequent trigger decide for the rare one. Each flag therefore moves
/// only its own counter.
#[test]
fn the_two_cadences_are_independent() {
    let lp = parse_mps(&fixture("degen3.mps")).expect("degen3 must parse");

    let periodic_only = solve(
        &lp,
        &Options {
            xb_resync_adaptive: false,
            ..opts(true)
        },
    );
    assert_eq!(periodic_only.status, Status::Optimal);
    assert_eq!(
        periodic_only.xb_adaptive_skips, 0,
        "the periodic flag must not skip long-chain firings"
    );
    assert!(
        periodic_only.xb_periodic_skips > 0,
        "the periodic flag must skip periods on its own, without the long-chain cadence armed"
    );

    let long_chain_only = solve(
        &lp,
        &Options {
            xb_resync_adaptive: true,
            ..opts(false)
        },
    );
    assert_eq!(long_chain_only.status, Status::Optimal);
    assert!(
        long_chain_only.xb_adaptive_skips > 0,
        "vacuous: the long-chain cadence skipped nothing on degen3"
    );
    assert_eq!(
        long_chain_only.xb_periodic_skips, 0,
        "the long-chain flag must not skip periods"
    );
}

/// **PPA-5.** The two constants are shared with the long-chain cadence (one rule, two triggers);
/// this pins that the periodic run actually reads them rather than the compiled values.
#[test]
fn the_shared_overrides_reach_the_periodic_cadence() {
    let lp = parse_mps(&fixture("degen3.mps")).expect("degen3 must parse");
    let armed = solve(&lp, &opts(true));
    assert!(
        armed.xb_periodic_skips > 0,
        "vacuous: the default cadence skips no period on degen3, so neither override can be seen"
    );

    // A quiet bar of 1e-30 disqualifies every non-zero drift, so only firings that replaced
    // exactly zero error can grow the run (the same property `xb_adaptive_resync_gate` records for
    // the long-chain run: the maintained vector is sometimes bit-exact against the recompute).
    let never_quiet = solve(
        &lp,
        &Options {
            xb_adaptive_quiet_fraction: Some(1e-30),
            ..opts(true)
        },
    );
    assert!(
        never_quiet.xb_periodic_skips < armed.xb_periodic_skips,
        "a quiet bar of 1e-30 must skip far fewer periods than the compiled 1/64: {} against {} \
         — the fraction is not reaching the periodic cadence",
        never_quiet.xb_periodic_skips,
        armed.xb_periodic_skips
    );

    // A cap of 1 lets the run never exceed one skipped period per firing.
    let cap_one = solve(
        &lp,
        &Options {
            xb_adaptive_skip_cap: Some(1),
            ..opts(true)
        },
    );
    assert!(
        cap_one.xb_periodic_skips <= cap_one.xb_periodic_resyncs,
        "at cap 1 the cadence can pass over at most one period per firing: {} skips against {} \
         firings",
        cap_one.xb_periodic_skips,
        cap_one.xb_periodic_resyncs
    );
    assert!(
        cap_one.xb_periodic_skips < armed.xb_periodic_skips,
        "a cap of 1 must skip fewer periods than the compiled 1024: {} against {} — the cap is not \
         reaching the periodic cadence",
        cap_one.xb_periodic_skips,
        armed.xb_periodic_skips
    );
}
