//! **The inversion's two seams — correctness gate.** The bump kernel's from-scratch INVERT
//! builds its working set on every call: two passes through the basis-column callback, a
//! column→rows adjacency for the singleton peel, and six-plus `O(m)` buffers allocated,
//! first-touched and freed per invert. Two seams take that out without moving a pivot:
//!
//! * `SparseLu::set_invert_single_pass` — the build reads the columns' stored runs, the peel
//!   finds a column singleton's row by the xor of its live rows and reads the column store as
//!   its adjacency (the rows of a row singleton's column walked ascending, sorted where the
//!   store's run does not ascend).
//! * `SparseLu::set_invert_persist` — the working set is sized in place across inverts.
//!
//! The lever's whole claim is **byte-identity** — the peel's pivot sequence is the carry's, so
//! `L`, `U` and every solve are the same bits — so the gate asserts bit-equality (objective
//! bits, iteration counts, refactorize counts) against the seams-off path for each seam alone
//! and both together, and that the seams engaged.
//!
//! * **ISG-1** ([`the_seams_are_on_by_default_and_the_off_path_never_runs_them`]): the seams
//!   are the default (ADR 0096 (the inversion builds its working set in one pass and keeps it across inverts)) and the callback build, reached by the off switches, is
//!   bit-identical and never runs them.
//! * **ISG-2** ([`each_seam_is_bit_identical_to_the_carry`]): on every fixture each seam, and
//!   both together, return the carry's bits; the single-pass build ran on every invert and the
//!   persist seam reused its working set (a fixture with more than one refactorize).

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

fn solve_arm(lp: &Lp, single_pass: bool, persist: bool) -> Solution {
    let basis = SparseLu::new(lp.num_rows());
    basis.set_invert_single_pass(single_pass);
    basis.set_invert_persist(persist);
    solve_with_basis(lp, &base(), basis)
}

#[track_caller]
fn assert_bit_identical(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert_eq!(
        carry.objective.to_bits(),
        lever.objective.to_bits(),
        "{name}: objective bits diverged — a seam moved a pivot of the inversion"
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

/// **ISG-1.** Promoted 2026-09-14 (ADR 0096 (the inversion builds its working set in one pass and keeps it across inverts)): both seams are the DEFAULT — the library `solve`
/// runs the single-pass build on every inversion — and the callback build with per-call
/// allocation is what now needs the off switches; it is still reachable, still bit-identical,
/// and never runs the seam.
#[test]
fn the_seams_are_on_by_default_and_the_off_path_never_runs_them() {
    let lp = load("25fv47.mps");
    let sol = solve(&lp, &base());
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(
        sol.invert_single_pass_inverts, sol.refactorizes,
        "the default path runs the single-pass build on every inversion (Tempo 0.9964, ADR 0096 (the inversion builds its working set in one pass and keeps it across inverts))"
    );
    assert!(sol.refactorizes >= 1);
    let off = solve_arm(&lp, false, false);
    assert_bit_identical("25fv47 (seams off)", &sol, &off);
    assert_eq!(
        off.invert_single_pass_inverts, 0,
        "the callback build must never run the single-pass seam"
    );
}

/// **ISG-2.** Each seam alone, and both together, are bit-identical to the carry on every
/// fixture; the single-pass build ran on every invert, and at least one fixture refactorized
/// more than once so the persistent working set was reused.
#[test]
fn each_seam_is_bit_identical_to_the_carry() {
    let mut reused = 0usize;
    for name in FIXTURES {
        let lp = load(name);
        let carry = solve_arm(&lp, false, false);
        assert_eq!(
            carry.status,
            Status::Optimal,
            "{name}: the carry must solve"
        );
        assert_eq!(
            carry.invert_single_pass_inverts, 0,
            "{name}: the carry never runs the seam"
        );
        let single = solve_arm(&lp, true, false);
        assert_bit_identical(&format!("{name} single-pass"), &carry, &single);
        assert_eq!(
            single.invert_single_pass_inverts, single.refactorizes,
            "{name}: the single-pass build must run on every invert"
        );
        let persist = solve_arm(&lp, false, true);
        assert_bit_identical(&format!("{name} persist"), &carry, &persist);
        assert_eq!(persist.invert_single_pass_inverts, 0);
        let both = solve_arm(&lp, true, true);
        assert_bit_identical(&format!("{name} both seams"), &carry, &both);
        assert_eq!(both.invert_single_pass_inverts, both.refactorizes);
        if carry.refactorizes >= 2 {
            reused += 1;
        }
    }
    assert!(
        reused >= 1,
        "at least one fixture must refactorize twice, or the persistent working set was never reused"
    );
}
