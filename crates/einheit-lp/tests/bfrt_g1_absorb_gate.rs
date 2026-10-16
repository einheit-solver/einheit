//! **The BFRT's pre-heap absorption stop — correctness gate.** With
//! [`DualRatioConfig::g1_absorb_skip`] on, the walk-skip pre-check decides the first group's
//! absorption stop from the unsorted breakpoints — every member boxed, the group's
//! `Σ|α|·width` in array order covering the leaving variable's step by the `1e-8` margin — and
//! skips the heapify and the walk as the non-boxed skip does. The claim is byte-identity with the
//! walk: in a release build the gate asserts bit-equality (objective bits, iteration counts,
//! refactorize counts) between the arms; in a debug build (`cargo test`'s default) the skip never
//! fires — the walk runs and the differential net in `dual_ratio.rs` asserts every prediction
//! against it, so a wrong prediction panics here rather than diverging.
//!
//! * **BGA-1** ([`the_absorb_skip_is_on_by_default_and_never_fires_off`]): the compiled default
//!   is the pre-heap stop (ADR 0100 (the first group's stop is decided before the heap is built)); the off arm never reports a decided call.
//! * **BGA-2** ([`the_absorb_skip_is_bit_identical_to_the_walk`]): on every fixture the on arm
//!   returns the walk's bits, and on the boxed fixtures it decided calls — the file cannot pass
//!   on a prediction that never fires.
//! * **BGA-3** ([`the_absorb_skip_holds_under_devex_and_the_gather_sweep`]): the same under the
//!   Devex pricer and the other leaving-row sweep shape.
//! * **BGA-4** ([`the_absorb_skip_holds_on_a_wide_boxed_root`]): on a MIPLIB root from the test
//!   instance cache (`seymour_root`, thousands of boxed columns) the on arm is exact and decided
//!   a share of calls — the regime the lever exists for.

mod common;

use common::{find_in_cache, fixture};
use einheit_lp::simplex::{ChuzrSweep, EdgeWeightMode, Options, PresolveMode, solve};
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

/// The fixtures whose walks stop at a boxed first group by absorption.
const BOXED: &[&str] = &[
    "80bau3b.mps",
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

fn solve_arm(lp: &Lp, on: bool, extra: impl FnOnce(&mut Options)) -> Solution {
    let mut opts = base();
    opts.dual.ratio.g1_absorb_skip = on;
    extra(&mut opts);
    solve(lp, &opts)
}

#[track_caller]
fn assert_bit_identical(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert_eq!(
        carry.objective.to_bits(),
        lever.objective.to_bits(),
        "{name}: objective bits diverged — the pre-heap absorption stop changed a ratio-test pick"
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

#[test]
fn the_absorb_skip_is_on_by_default_and_never_fires_off() {
    assert!(
        Options::default().dual.ratio.g1_absorb_skip,
        "the first group's absorption stop is decided before the heap by default; \
         `--set lp.simplex.method.dual.ratio_test.g1_absorb_skip=false` reaches the carry's walk"
    );
    let sol = solve_arm(&load("80bau3b.mps"), false, |_| {});
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(
        sol.bfrt_g1_absorb_skips, 0,
        "the walk must never report a decided call"
    );
}

#[test]
fn the_absorb_skip_is_bit_identical_to_the_walk() {
    for name in FIXTURES {
        let lp = load(name);
        let carry = solve_arm(&lp, false, |_| {});
        assert_eq!(carry.status, Status::Optimal, "{name}: the walk must solve");
        let on = solve_arm(&lp, true, |_| {});
        assert_bit_identical(name, &carry, &on);
        assert_eq!(carry.bfrt_g1_absorb_skips, 0);
        if BOXED.contains(name) {
            assert!(
                on.bfrt_g1_absorb_skips > 0,
                "{name}: the pre-heap absorption stop never decided a call — the gate would be vacuous"
            );
        }
    }
}

#[test]
fn the_absorb_skip_holds_under_devex_and_the_gather_sweep() {
    for name in ["25fv47.mps", "80bau3b.mps", "node-lp-mcsched-s0-d10.mps"] {
        let lp = load(name);
        let devex = |o: &mut Options| o.edge_weight = EdgeWeightMode::DualDevex;
        let gather = |o: &mut Options| o.chuzr_sweep = ChuzrSweep::Gather;
        let carry = solve_arm(&lp, false, devex);
        assert_eq!(carry.status, Status::Optimal, "{name}/devex: must solve");
        assert_bit_identical(
            &format!("{name}/devex"),
            &carry,
            &solve_arm(&lp, true, devex),
        );
        let carry = solve_arm(&lp, false, gather);
        assert_eq!(carry.status, Status::Optimal, "{name}/gather: must solve");
        assert_bit_identical(
            &format!("{name}/gather"),
            &carry,
            &solve_arm(&lp, true, gather),
        );
    }
}

#[test]
fn the_absorb_skip_holds_on_a_wide_boxed_root() {
    let name = "seymour_root";
    let Some(path) = find_in_cache("node-lp-work", &format!("{name}.mps")) else {
        let note = format!(
            "node-lp-work/{name}.mps not found in the test instance cache — run \
             `cargo run -p einheit-lp --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("{note}; skipping");
        return;
    };
    let lp =
        parse_mps(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}")))
            .unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let carry = solve_arm(&lp, false, |_| {});
    assert_eq!(carry.status, Status::Optimal, "{name}: the walk must solve");
    let on = solve_arm(&lp, true, |_| {});
    assert_bit_identical(name, &carry, &on);
    assert!(
        on.bfrt_g1_absorb_skips > 0,
        "{name}: the pre-heap absorption stop decided none of {} pivots' ratio tests — the wide \
         boxed regime should decide some",
        on.iters
    );
}
