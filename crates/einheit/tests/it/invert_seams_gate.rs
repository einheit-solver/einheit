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
//! * **ISG-2** ([`each_seam_is_bit_identical_to_the_carry`]): on every fixture each seam, and
//!   both together, return the carry's bits, and the single-pass build ran on every invert. One
//!   test per fixture, so each has the whole per-test time budget and the runner spreads them
//!   over its threads; the fixtures that refactorize more than once
//!   ([`REUSING`]) also assert so, because the persist seam reuses its working set only from the
//!   second invert on.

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

fn solve_arm(lp: &Model, single_pass: bool, persist: bool) -> Solution {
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

fn load(name: &str) -> Model {
    parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"))
}

/// Fixtures that refactorize more than once on the carry, so the persist seam reuses its
/// working set on them. The gate cannot pass on a persist seam that was never exercised.
const REUSING: &[&str] = &["25fv47.mps", "80bau3b.mps", "greenbea.mps"];

/// **ISG-2.** Each seam alone, and both together, are bit-identical to the carry on `name`; the
/// single-pass build ran on every invert.
fn each_seam_is_bit_identical_to_the_carry(name: &str) {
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
    if REUSING.contains(&name) {
        assert!(
            carry.refactorizes >= 2,
            "{name}: must refactorize twice, or the persistent working set is never reused \
             (it refactorized {} times)",
            carry.refactorizes
        );
    }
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

        /// The tests above cover [`FIXTURES`] exactly, and every [`REUSING`] fixture is one of them.
        #[test]
        fn the_per_fixture_tests_cover_the_fixture_list() {
            assert_eq!(FIXTURES, &[$($file),*]);
            assert!(REUSING.iter().all(|f| FIXTURES.contains(f)));
        }
    };
}

per_fixture! {
    isg2_afiro => "afiro.mps",
    isg2_adlittle => "adlittle.mps",
    isg2_25fv47 => "25fv47.mps",
    isg2_degen3 => "degen3.mps",
    isg2_80bau3b => "80bau3b.mps",
    isg2_greenbea => "greenbea.mps",
    isg2_node_lp_root_sct2 => "node-lp-root-sct2.mps",
    isg2_node_lp_mcsched_s0_d10 => "node-lp-mcsched-s0-d10.mps",
    isg2_ran14x18_disj_8 => "ran14x18-disj-8.mps",
}
