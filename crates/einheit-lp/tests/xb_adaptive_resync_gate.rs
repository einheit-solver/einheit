//! **The adaptive long-chain resync cadence** (`Options::xb_resync_adaptive`) — firing on the drift
//! the last firing replaced instead of on position in the eta window.
//!
//! The carry resyncs on **every** pivot inside the last `XB_RESYNC_MARGIN` steps of the eta budget,
//! whatever the model. Armed, the guard keeps firing until a firing shows the error it replaced was
//! quiet, then skips a run that doubles after each further quiet firing and collapses to zero the
//! moment one is not. The measurement is free — the guard recomputes `x_B` anyway, so the drift is a
//! by-product of work already done.
//!
//! What makes this testable without a benchmark: the drift splits the corpus by orders of magnitude
//! and two of the split's members are fixtures. `degen3` replaces `5e-12` at every firing;
//! `25fv47` replaces more than `1e-7` on 68 of its 99 (measured 2026-09-10). A cadence that reads
//! the drift must back off on the first and hold on the second, and one that merely counts pivots
//! cannot tell them apart.
//!
//! * **ADP-1** ([`the_cadence_is_off_by_default_and_skips_nothing`]): the compiled default is the
//!   positional carry, and it passes over no firing.
//! * **ADP-2** ([`a_quiet_model_backs_the_guard_off`]): on `degen3` the armed cadence fires a small
//!   fraction of the carry's count and reaches the same optimum.
//! * **ADP-3** ([`a_drifting_model_keeps_the_guard_on`]): on `25fv47` it does **not** back off — the
//!   complement without which ADP-2 would also pass on a cadence that simply stops firing.
//! * **ADP-4** ([`an_absent_override_is_the_compiled_constant`]): the two constants are exposed so a
//!   forge sweep can vary them per solve, and an unflagged solve must be byte-identical to the one
//!   that read the constants directly — otherwise the sweep's own baseline is not the carry.
//! * **ADP-5** ([`the_overrides_actually_reach_the_cadence`]): each override changes the behaviour
//!   it names. Without this, ADP-4 would also pass on a wiring that silently ignores both.

mod common;

use common::fixture;
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::mps::parse_mps;

/// Presolve off: the guard is being measured on the raw model, and the reduced one is a different
/// conditioning problem.
fn opts(adaptive: bool) -> Options {
    Options {
        presolve: PresolveMode::Off,
        xb_resync_adaptive: adaptive,
        ..Options::default()
    }
}

/// The armed cadence with one or both constants overridden — `None` takes the compiled value.
fn opts_tuned(quiet: Option<f64>, cap: Option<u32>) -> Options {
    Options {
        xb_adaptive_quiet_fraction: quiet,
        xb_adaptive_skip_cap: cap,
        ..opts(true)
    }
}

fn solve_fixture(name: &str, adaptive: bool) -> Solution {
    let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let sol = solve(&lp, &opts(adaptive));
    assert_eq!(sol.status, Status::Optimal, "{name} must solve to Optimal");
    sol
}

/// **ADP-1.** Promoted 2026-09-12: the cadence is the DEFAULT, and turning it off is what now
/// needs a flag. The positional arm is still reachable (`lp.simplex.resync.adaptive = false`) and is still
/// the thing the measured cadence is measured against, so this case keeps both halves — it just
/// swapped which one is the default.
#[test]
fn the_cadence_is_on_by_default_and_the_positional_arm_skips_nothing() {
    assert!(
        Options::default().xb_resync_adaptive,
        "the long-chain guard fires on the drift it last replaced by default (Tempo 0.9017, \
         ADR 0091 (the long-chain x_B guard fires on measured drift)); `--set lp.simplex.resync.adaptive=false` is the off switch"
    );
    let carry = solve_fixture("degen3.mps", false);
    assert!(
        carry.xb_resyncs > 0,
        "vacuous fixture: the long-chain guard never fired, so neither arm below reads anything"
    );
    assert_eq!(
        carry.xb_adaptive_skips, 0,
        "the positional arm passes over no firing, by construction"
    );
    // …and the promoted default does skip, which is what makes the flip observable rather than
    // asserted: a promotion that changed no behaviour would pass the line above and nothing else.
    let promoted = solve_fixture("degen3.mps", true);
    assert!(
        promoted.xb_adaptive_skips > 0,
        "the promoted default must actually skip firings on degen3, or the flip is cosmetic"
    );
    assert!(
        promoted.xb_resyncs < carry.xb_resyncs,
        "skipping firings must leave fewer resyncs: {} against the positional arm's {}",
        promoted.xb_resyncs,
        carry.xb_resyncs
    );
}

/// **ADP-2.**
#[test]
fn a_quiet_model_backs_the_guard_off() {
    let carry = solve_fixture("degen3.mps", false);
    let armed = solve_fixture("degen3.mps", true);

    assert!(
        armed.xb_adaptive_skips > 0,
        "the cadence passed over nothing on a model whose drift is 5e-12 — it is not reading the \
         drift, and every wall read on it would be carry-vs-carry"
    );
    assert!(
        armed.xb_resyncs * 4 < carry.xb_resyncs,
        "on a quiet model the cadence must back off hard: {} firings armed against {} positional",
        armed.xb_resyncs,
        carry.xb_resyncs
    );
    assert!(
        (armed.objective - carry.objective).abs() <= 1e-6 * (1.0 + carry.objective.abs()),
        "armed objective {} differs from the carry's {}",
        armed.objective,
        carry.objective
    );
}

/// **ADP-3.**
#[test]
fn a_drifting_model_keeps_the_guard_on() {
    let carry = solve_fixture("25fv47.mps", false);
    let armed = solve_fixture("25fv47.mps", true);

    assert!(
        carry.xb_resyncs > 0,
        "vacuous fixture: the guard never fired on 25fv47"
    );
    // 68 of 25fv47's 99 firings replace more than the feasibility tolerance, so a cadence that
    // reads the drift is reset far more often than it doubles. Half the carry's count is a wide
    // bar; a cadence that had simply stopped firing would be nowhere near it.
    assert!(
        armed.xb_resyncs * 2 >= carry.xb_resyncs,
        "the cadence backed off on a model that drifts past the tolerance: {} firings armed \
         against {} positional — a quiet-model win bought here is bought by not looking",
        armed.xb_resyncs,
        carry.xb_resyncs
    );
    assert!(
        (armed.objective - carry.objective).abs() <= 1e-6 * (1.0 + carry.objective.abs()),
        "armed objective {} differs from the carry's {}",
        armed.objective,
        carry.objective
    );
}

/// **ADP-4.** A sweep varies these per solve; its baseline arm passes neither flag, so "no
/// override" has to mean *exactly* the compiled constant — not "close to it".
#[test]
fn an_absent_override_is_the_compiled_constant() {
    assert!(
        Options::default().xb_adaptive_quiet_fraction.is_none()
            && Options::default().xb_adaptive_skip_cap.is_none(),
        "the overrides default to the compiled constants, which is what makes an unflagged run the \
         carry"
    );
    let lp = parse_mps(&fixture("degen3.mps")).expect("degen3 must parse");
    let implicit = solve(&lp, &opts(true));
    let explicit = solve(&lp, &opts_tuned(Some(1.0 / 64.0), Some(1024)));

    assert_eq!(
        (implicit.xb_resyncs, implicit.xb_adaptive_skips),
        (explicit.xb_resyncs, explicit.xb_adaptive_skips),
        "passing the compiled values explicitly changed the cadence, so the unflagged arm is not \
         the carry the sweep will compare against"
    );
    assert_eq!(
        implicit.iters, explicit.iters,
        "the pivot path must not move either"
    );
}

/// **ADP-5.** The complement: a wiring that parsed both flags and dropped them on the floor would
/// pass ADP-4 and every other case in this file.
#[test]
fn the_overrides_actually_reach_the_cadence() {
    let lp = parse_mps(&fixture("degen3.mps")).expect("degen3 must parse");
    let armed = solve(&lp, &opts(true));
    assert!(
        armed.xb_adaptive_skips > 0,
        "vacuous: the default cadence skips nothing on degen3, so neither override can be seen"
    );

    // degen3's firings replace ~5e-12, so a bar far below that disqualifies almost all of them and
    // the backoff barely starts.
    //
    // NOT "never starts": the test read `== 0` first and failed at 26. The bar is a strict `<`, so a
    // firing that replaced EXACTLY zero error is quiet under any positive fraction — and 26 of
    // degen3's firings replace exactly zero. That is a property of the guard worth knowing (the
    // maintained vector is sometimes bit-exact against the recompute) and it means no positive
    // fraction can drive the skip count to zero. The directional claim is the honest one.
    let never_quiet = solve(&lp, &opts_tuned(Some(1e-30), None));
    assert!(
        never_quiet.xb_adaptive_skips < armed.xb_adaptive_skips,
        "a quiet bar of 1e-30 disqualifies every non-zero drift on this model, so it must skip far \
         less than the compiled 1/64: {} against {} — the fraction is not reaching the cadence",
        never_quiet.xb_adaptive_skips,
        armed.xb_adaptive_skips
    );

    // The cap bounds the doubling run, so a cap of 1 must leave more firings standing than the
    // compiled 1024 does.
    let tight_cap = solve(&lp, &opts_tuned(None, Some(1)));
    assert!(
        tight_cap.xb_resyncs > armed.xb_resyncs,
        "a skip cap of 1 must fire more often than the compiled 1024: {} against {} — the cap is \
         not reaching the cadence",
        tight_cap.xb_resyncs,
        armed.xb_resyncs
    );
    assert_eq!(
        never_quiet.status,
        Status::Optimal,
        "an override must not change the answer"
    );
    assert_eq!(
        tight_cap.status,
        Status::Optimal,
        "an override must not change the answer"
    );
}
