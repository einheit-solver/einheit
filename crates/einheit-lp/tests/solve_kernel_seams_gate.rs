//! **The packed sparse solves' two seams — correctness gate.** The hyper-sparse FTRAN and BTRAN
//! of the packed Forrest–Tomlin scheme reach their support by a depth-first pass, order the
//! reached set (ascending step for a forward leg, ascending sequence position for a back leg)
//! and run the numeric pass in that order, which is what makes them bit-identical to the dense
//! sweeps. Two seams take the per-call constant out of that path without touching the order:
//!
//! * `SparseLu::set_solve_mark_walk` — the reached set is ordered by marking each key in a
//!   two-level bitset and walking the set words upward, in place of a sort. Keys are unique, so
//!   the walk emits exactly the sorted sequence.
//! * `SparseLu::set_solve_reach_in_place` — the reach pass walks each node's packed run through
//!   a cursor instead of copying it per frame; the same children in the same order.
//!
//! The lever's whole claim is **byte-identity**, so the gate asserts bit-equality — objective
//! bits, iteration counts, refactorize counts — against the seam-off path, for each seam alone
//! and for both together, and that the mark-walk's own debug assertions (the emitted order is
//! strictly ascending, no node lost) hold on every fixture.
//!
//! * **SKS-1** ([`the_seams_are_on_by_default_and_the_off_path_never_walks`]): the seams are
//!   the default (ADR 0095 (the packed sparse solves order their reached set by a mark-walk and reach in place)) and the sort-and-copy path, reached by the off switches, is
//!   bit-identical and never walks.
//! * **SKS-2** ([`each_seam_is_bit_identical_to_the_carry`]): on every fixture each seam, and
//!   both together, return the carry's bits; the mark-walk engages (a reached set of at least
//!   `MARK_WALK_MIN_NODES`) on at least one fixture, so the file cannot pass on a walk that never
//!   ran.
//! * **SKS-3** ([`the_in_place_reach_honours_the_cancel_budget`]): under the hyper-sparse cancel
//!   the in-place reach gives up exactly where the copying reach does — the same cancel count and
//!   the same bits — on fixtures where the cancel fires.

mod common;

use common::fixture;
use einheit_lp::SparseLu;
use einheit_lp::simplex::{Options, PresolveMode, solve, solve_with_basis};
use einheit_lp::solution::{Solution, Status};
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

const FIXTURES: &[&str] = &[
    "afiro.mps",
    "adlittle.mps",
    "25fv47.mps",
    "degen3.mps",
    "80bau3b.mps",
    "greenbea.mps",
    "node-lp-root-sct2.mps",
    "node-lp-mcsched-s0-d10.mps",
    "ran14x18-disj-8.mps",
];

fn base() -> Options {
    Options {
        presolve: PresolveMode::Off,
        slipstream_route: false,
        ..Options::default()
    }
}

fn solve_arm(lp: &Lp, mark_walk: bool, in_place: bool, cancel: Option<f64>) -> Solution {
    let basis = SparseLu::new(lp.num_rows());
    basis.set_solve_mark_walk(mark_walk);
    basis.set_solve_reach_in_place(in_place);
    if cancel.is_some() {
        basis.set_hyper_cancel(cancel);
    }
    solve_with_basis(lp, &base(), basis)
}

#[track_caller]
fn assert_bit_identical(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert_eq!(
        carry.objective.to_bits(),
        lever.objective.to_bits(),
        "{name}: objective bits diverged — a seam changed the numeric order"
    );
    assert_eq!(carry.iters, lever.iters, "{name}: iteration count diverged");
    assert_eq!(
        carry.refactorizes, lever.refactorizes,
        "{name}: refactorize count diverged"
    );
}

fn load(name: &str) -> Lp {
    parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"))
}

/// **SKS-1.** Promoted 2026-09-14 (ADR 0095 (the packed sparse solves order their reached set by a mark-walk and reach in place)): both seams are the DEFAULT — the library `solve`
/// orders its reached sets by the mark-walk — and the sort-and-copy path is what now needs the
/// off switches; it is still reachable, still bit-identical, and never walks.
#[test]
fn the_seams_are_on_by_default_and_the_off_path_never_walks() {
    let lp = load("greenbea.mps");
    let sol = solve(&lp, &base());
    assert_eq!(sol.status, Status::Optimal);
    assert!(
        sol.solve_mark_walk_emits > 0,
        "the default path orders its reached sets by the mark-walk (Tempo 0.9855, ADR 0095 (the packed sparse solves order their reached set by a mark-walk and reach in place))"
    );
    let off = solve_arm(&lp, false, false, None);
    assert_bit_identical("greenbea (seams off)", &sol, &off);
    assert_eq!(
        off.solve_mark_walk_emits, 0,
        "the sort-and-copy arm must never order a reached set by the mark-walk"
    );
}

/// **SKS-2.** Each seam alone, and both together, are bit-identical to the carry on every
/// fixture; the mark-walk engages on at least one.
#[test]
fn each_seam_is_bit_identical_to_the_carry() {
    let mut engaged = 0usize;
    for name in FIXTURES {
        let lp = load(name);
        let carry = solve_arm(&lp, false, false, None);
        assert_eq!(
            carry.status,
            Status::Optimal,
            "{name}: the carry must solve"
        );
        assert_eq!(
            carry.solve_mark_walk_emits, 0,
            "{name}: the carry never walks"
        );
        let walk = solve_arm(&lp, true, false, None);
        assert_bit_identical(&format!("{name} mark-walk"), &carry, &walk);
        let in_place = solve_arm(&lp, false, true, None);
        assert_bit_identical(&format!("{name} in-place reach"), &carry, &in_place);
        assert_eq!(
            in_place.solve_mark_walk_emits, 0,
            "{name}: the reach seam never walks"
        );
        let both = solve_arm(&lp, true, true, None);
        assert_bit_identical(&format!("{name} both seams"), &carry, &both);
        assert_eq!(
            walk.solve_mark_walk_emits, both.solve_mark_walk_emits,
            "{name}: the reach seam must not change which legs the walk orders"
        );
        if walk.solve_mark_walk_emits > 0 {
            engaged += 1;
        }
    }
    assert!(
        engaged >= 1,
        "the mark-walk must order at least one reached set of MARK_WALK_MIN_NODES or more \
         across the fixtures; otherwise the gate passes on a walk that never ran"
    );
}

/// **SKS-3.** The in-place reach gives up exactly where the copying reach does under the
/// hyper-sparse cancel: the same cancel count and the same bits, on a fixture where the cancel
/// fires.
#[test]
fn the_in_place_reach_honours_the_cancel_budget() {
    let mut fired = 0usize;
    for name in ["80bau3b.mps", "greenbea.mps", "degen3.mps"] {
        let lp = load(name);
        let carry = solve_arm(&lp, false, false, Some(0.02));
        let both = solve_arm(&lp, true, true, Some(0.02));
        assert_eq!(
            carry.status,
            Status::Optimal,
            "{name}: the carry must solve"
        );
        assert_bit_identical(&format!("{name} under the cancel"), &carry, &both);
        assert_eq!(
            carry.hyper_cancels, both.hyper_cancels,
            "{name}: the in-place reach cancelled a different number of solves"
        );
        if carry.hyper_cancels > 0 {
            fired += 1;
        }
    }
    assert!(
        fired >= 1,
        "the cancel must fire on at least one of the three fixtures at 2% of m, or the budget \
         path was never exercised"
    );
}
