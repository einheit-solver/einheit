//! **The primal pricing's movability screen** (`Options::primal_fixed_screen`) — a fixed
//! nonbasic (`lo == hi`) is never priced as an entering candidate.
//!
//! The incident: dfl001's perturbation cleanup — the primal phase 2 the dual driver runs after
//! stripping its cost perturbation — spent 781 pivots on a basis that was already optimal: zero
//! wrong signs at entry, no objective change, and every entering variable a fixed equality-row
//! slack whose reduced cost happened to be wrong-signed for its arbitrary seat. Each "pivot" was
//! a zero-width bound flip that changed nothing but the slack's seat, paid for with a full
//! pricing pass (a cost BTRAN plus every reduced cost). The dual ratio test already screens
//! fixed columns out (they carry no dual sign condition); the primal pricer did not.
//!
//! Arms (the `lever-gate` two-arm shape):
//!
//! * **Same-optimum** — over a sweep of equality-row fixtures, solved through the shipped
//!   composition (presolve → geometric-mean scaling → the dual carry with the Devex primal
//!   cleanup), the screened solve reaches the unscreened carry's optimum with a feasible,
//!   objective-consistent point.
//! * **Non-vacuity** — the cleanup's pivot count summed over the sweep is strictly smaller with
//!   the screen on, and strictly positive with it off: the fixtures make the unscreened cleanup
//!   price fixed slacks, so the same-optimum arm cannot be vacuously green.
//!
//! Correctness, never a specific run (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)/05): status, objectives, feasibility, and
//! the aggregate observable — never a vertex or a pivot path.

mod common;

use common::{FeasBand, assert_metric_strictly_greater, assert_same_optimum, fixture};
use einheit_lp::basis::SparseLu;
use einheit_lp::pricing::Devex;
use einheit_lp::scaling::GeometricMean;
use einheit_lp::simplex::{
    Options, PresolveMode, solve_scaled, solve_with_presolve, solve_with_pricing,
};
use einheit_lp::solution::Solution;
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

/// The sweep: equality-row fixtures whose unscreened perturbation cleanup prices fixed slacks
/// (measured on the carry, presolve ON, by the fixture screen that sized this lever). Each
/// entry carries the feasibility band its conditioning needs.
const SWEEP: &[(&str, FeasBand)] = &[
    ("25fv47.mps", FeasBand::Relative),
    ("degen3.mps", FeasBand::Absolute),
    ("80bau3b.mps", FeasBand::Relative),
    ("greenbea.mps", FeasBand::Relative),
];

/// Solve through the **shipped composition**: presolve → the gated geometric-mean scaling →
/// the dual carry (Devex primal pricing for the cleanup) — what the CLI binary executes.
fn solve_shipped(lp: &Lp, opts: &Options) -> Solution {
    solve_with_presolve(lp, true, |model| {
        solve_scaled(model, &GeometricMean::default(), |m| {
            solve_with_pricing(m, opts, SparseLu::new(m.num_rows()), Devex::new())
        })
    })
}

fn solve_arm(lp: &Lp, screen: bool) -> Solution {
    let opts = Options {
        // pinned explicitly so the arm keeps its meaning across a default flip.
        primal_fixed_screen: screen,
        presolve: PresolveMode::On,
        max_iters: 300_000,
        time_limit: Some(300.0),
        ..Options::default()
    };
    solve_shipped(lp, &opts)
}

/// Same-optimum over the sweep, plus the aggregate non-vacuity read.
#[test]
fn primal_fixed_screen_same_optimum_and_fires() {
    let mut cleanup_off = 0u64;
    let mut cleanup_on = 0u64;
    for &(name, band) in SWEEP {
        let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_same_optimum(name, &lp, &oracle, &challenger, band);
        cleanup_off += oracle.phases.primal2.iters;
        cleanup_on += challenger.phases.primal2.iters;
    }
    // The fixtures must exercise the mechanism: the unscreened cleanup prices fixed slacks
    // here, or the same-optimum arm above proves nothing about the screen.
    assert!(
        cleanup_off > 0,
        "the sweep's unscreened primal cleanup took no pivots — no fixture exercises the screen"
    );
    assert_metric_strictly_greater(
        cleanup_off,
        cleanup_on,
        "primal fixed screen: cleanup pivots OFF vs ON over the sweep",
    );
}

/// The compiled default is pinned here as well as in `Options`' own pin: a flip must update
/// both, and the arm above keeps its meaning either way because it pins the field explicitly.
#[test]
fn primal_fixed_screen_default_pin() {
    assert!(
        Options::default().primal_fixed_screen,
        "primal_fixed_screen is the shipped default (ADR 0076 (the primal pricing screens fixed nonbasics)) — `--set lp.simplex.method.primal.fixed_screen=false` is the pre-flip carry"
    );
}
