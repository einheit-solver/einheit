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

mod common;

use common::fixture;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};

/// Presolve off: the guard is being measured on the raw model, and the reduced one is a different
/// conditioning problem.
fn opts(adaptive: bool) -> Options {
    Options {
        presolve: PresolveMode::Off,
        xb_resync_adaptive: adaptive,
        ..Options::default()
    }
}

fn solve_fixture(name: &str, adaptive: bool) -> Solution {
    let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let sol = solve(&lp, &opts(adaptive));
    assert_eq!(sol.status, Status::Optimal, "{name} must solve to Optimal");
    sol
}

/// **ADP-1.**
#[test]
fn the_cadence_is_off_by_default_and_skips_nothing() {
    assert!(
        !Options::default().xb_resync_adaptive,
        "the long-chain guard fires on position by default; the measured cadence races default-off"
    );
    let carry = solve_fixture("degen3.mps", false);
    assert!(
        carry.xb_resyncs > 0,
        "vacuous fixture: the long-chain guard never fired, so neither arm below reads anything"
    );
    assert_eq!(
        carry.xb_adaptive_skips, 0,
        "the positional carry passes over no firing, by construction"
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
