//! **The packed sparse solves' three seams — correctness gate.** The hyper-sparse FTRAN and BTRAN
//! of the packed Forrest–Tomlin scheme reach their support by a depth-first pass, order the
//! reached set (ascending step for a forward leg, ascending sequence position for a back leg)
//! and run the numeric pass in that order, which is what makes them bit-identical to the dense
//! sweeps. Three seams take the per-call constant out of that path without touching the order:
//!
//! * `SparseLu::set_solve_mark_walk` — the reached set is ordered by marking each key in a
//!   two-level bitset and walking the set words upward, in place of a sort. Keys are unique, so
//!   the walk emits exactly the sorted sequence.
//! * `SparseLu::set_solve_reach_in_place` — the reach pass walks each node's packed run through
//!   a cursor instead of copying it per frame; the same children in the same order.
//! * `SparseLu::set_solve_key_order` — the FTRAN's legs take no reach pass and no ordering pass:
//!   each node is solved as it is taken, least key first (or greatest), from a key-ordered
//!   bitset, which is the sorted order of the same reached set — less the downstream of a node
//!   solved to an exact zero, which it does not walk (ADR 0215 (the forward solve stops below an
//!   exact zero)). Every value is the full closure's (`ftran_exact_zero_stop_gate.rs` pins that
//!   per solve), but the routing estimates read the shorter walk, so a whole solve under this
//!   seam is held to the carry's optimum, not its bits.
//!
//! The lever's whole claim is **byte-identity**, so the gate asserts bit-equality — objective
//! bits, iteration counts, refactorize counts — against the seam-off path, for each seam alone
//! and for all together, and that the mark-walk's own debug assertions (the emitted order is
//! strictly ascending, no node lost) hold on every fixture.
//!
//! * **SKS-2** ([`each_seam_is_bit_identical_to_the_carry`]): on every fixture each seam, and
//!   both together, return the carry's bits. One test per fixture, so each has the whole per-test
//!   time budget and the runner spreads them over its threads; the fixtures in [`ENGAGING`] also
//!   assert that the mark-walk engages (a reached set of at least `MARK_WALK_MIN_NODES`), so the
//!   file cannot pass on a walk that never ran.
//! * **SKS-3** ([`the_in_place_reach_honours_the_cancel_budget`]): under the hyper-sparse cancel
//!   the in-place reach gives up exactly where the copying reach does — the same cancel count and
//!   the same bits — on fixtures where the cancel fires.

use crate::common;

use common::fixture;
use einheit::lp::SparseLu;
use einheit::lp::simplex::{Options, PresolveMode, solve_with_basis};
use einheit::lp::solution::{Solution, Status};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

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
        slipstream_by_size: false,
        ..Options::default()
    }
}

fn solve_arm(
    lp: &Model,
    mark_walk: bool,
    in_place: bool,
    key_order: bool,
    cancel: Option<f64>,
) -> Solution {
    let basis = SparseLu::new(lp.num_rows());
    basis.set_solve_mark_walk(mark_walk);
    basis.set_solve_reach_in_place(in_place);
    basis.set_solve_key_order(key_order);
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

/// The key-ordered FTRAN walks less than the reach, so the routing it feeds may take another path:
/// the same status and the same optimum to round-off.
#[track_caller]
fn assert_same_optimum(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert!(
        (carry.objective - lever.objective).abs() <= 1e-9 * (1.0 + carry.objective.abs()),
        "{name}: objective {} against the carry's {}",
        lever.objective,
        carry.objective
    );
}

fn load(name: &str) -> Model {
    parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"))
}

/// Fixtures on which the mark-walk orders at least one reached set of `MARK_WALK_MIN_NODES` or
/// more. The gate cannot pass on a walk that never ran.
const ENGAGING: &[&str] = &["80bau3b.mps", "greenbea.mps"];

/// **SKS-2.** Each seam alone, and both together, are bit-identical to the carry on `name`.
fn each_seam_is_bit_identical_to_the_carry(name: &str) {
    let lp = load(name);
    let carry = solve_arm(&lp, false, false, false, None);
    assert_eq!(
        carry.status,
        Status::Optimal,
        "{name}: the carry must solve"
    );
    assert_eq!(
        carry.solve_mark_walk_emits, 0,
        "{name}: the carry never walks"
    );
    let walk = solve_arm(&lp, true, false, false, None);
    assert_bit_identical(&format!("{name} mark-walk"), &carry, &walk);
    if ENGAGING.contains(&name) {
        assert!(
            walk.solve_mark_walk_emits > 0,
            "{name}: the mark-walk must order at least one reached set of MARK_WALK_MIN_NODES \
             or more; otherwise the gate passes on a walk that never ran"
        );
    }
    let in_place = solve_arm(&lp, false, true, false, None);
    assert_bit_identical(&format!("{name} in-place reach"), &carry, &in_place);
    assert_eq!(
        in_place.solve_mark_walk_emits, 0,
        "{name}: the reach seam never walks"
    );
    let both = solve_arm(&lp, true, true, false, None);
    assert_bit_identical(&format!("{name} both seams"), &carry, &both);
    let keyed = solve_arm(&lp, false, false, true, None);
    assert_same_optimum(&format!("{name} key order"), &carry, &keyed);
    let all = solve_arm(&lp, true, true, true, None);
    assert_same_optimum(&format!("{name} all seams"), &carry, &all);
    assert_eq!(
        walk.solve_mark_walk_emits, both.solve_mark_walk_emits,
        "{name}: the reach seam must not change which legs the walk orders"
    );
}

/// One `#[test]` per fixture of [`FIXTURES`].
macro_rules! per_fixture {
    ($($test:ident => $file:literal),* $(,)?) => {
        $(
            #[test]
            fn $test() {
                each_seam_is_bit_identical_to_the_carry($file);
            }
        )*

        /// The tests above cover [`FIXTURES`] exactly, and every [`ENGAGING`] fixture is one of them.
        #[test]
        fn the_per_fixture_tests_cover_the_fixture_list() {
            assert_eq!(FIXTURES, &[$($file),*]);
            assert!(ENGAGING.iter().all(|f| FIXTURES.contains(f)));
        }
    };
}

per_fixture! {
    sks2_afiro => "afiro.mps",
    sks2_adlittle => "adlittle.mps",
    sks2_25fv47 => "25fv47.mps",
    sks2_degen3 => "degen3.mps",
    sks2_80bau3b => "80bau3b.mps",
    sks2_greenbea => "greenbea.mps",
    sks2_node_lp_root_sct2 => "node-lp-root-sct2.mps",
    sks2_node_lp_mcsched_s0_d10 => "node-lp-mcsched-s0-d10.mps",
    sks2_ran14x18_disj_8 => "ran14x18-disj-8.mps",
}

/// **SKS-3.** The in-place reach gives up exactly where the copying reach does under the
/// hyper-sparse cancel: the same cancel count and the same bits, on a fixture where the cancel
/// fires. The key-ordered solve stops below exact zeros, so its budget counts a shorter walk and
/// is not held to the copying reach's cancels.
#[test]
fn the_in_place_reach_honours_the_cancel_budget() {
    let mut fired = 0usize;
    for name in ["80bau3b.mps", "greenbea.mps", "degen3.mps"] {
        let lp = load(name);
        let carry = solve_arm(&lp, false, false, false, Some(0.02));
        let both = solve_arm(&lp, true, true, false, Some(0.02));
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
