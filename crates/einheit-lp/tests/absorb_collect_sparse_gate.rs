//! **The sparse dual update's crossing-candidate collection — correctness gate.** With
//! [`DualConfig::absorb_collect_sparse`] on, the sparse-α reduced-cost update tests the value it
//! just wrote with `crossing_candidate` — the superset of `crossed` the dense path already
//! collects with — and the crossing absorption walks the survivors, in touched order, instead of
//! re-walking the whole touched support with four scattered loads a column. The claim is
//! byte-identity with the full walk: the gate asserts bit-equality (objective bits, iteration
//! counts, refactorize counts) between the arms.
//!
//! * **ACS-1** ([`the_sparse_collection_is_on_by_default_and_never_fires_off`]): the compiled
//!   default is the collection (ADR 0101 (the absorption walks only what can have crossed)); the off arm never reports a candidate walk.
//! * **ACS-2** ([`the_sparse_collection_is_bit_identical_to_the_walk`]): on every fixture the on
//!   arm returns the walk's bits, and on the boxed fixtures it walked candidates — the file
//!   cannot pass on a collection that never fires.
//! * **ACS-3** ([`the_sparse_collection_holds_under_devex_and_the_gather_sweep`]): the same under
//!   the Devex pricer and the other leaving-row sweep shape.
//! * **ACS-4** ([`the_sparse_collection_holds_on_a_wide_boxed_root`]): on a MIPLIB root from the
//!   test instance cache (`seymour_root`, thousands of boxed columns) the on arm is exact and
//!   walked candidates on most pivots.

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
    opts.dual.absorb_collect_sparse = on;
    extra(&mut opts);
    solve(lp, &opts)
}

#[track_caller]
fn assert_bit_identical(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert_eq!(
        carry.objective.to_bits(),
        lever.objective.to_bits(),
        "{name}: objective bits diverged — the sparse candidate collection changed a ratio-test pick"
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
fn the_sparse_collection_is_on_by_default_and_never_fires_off() {
    assert!(
        Options::default().dual.absorb_collect_sparse,
        "ADR 0101: the absorption walks only what can have crossed by default; \
         `--set lp.simplex.method.dual.ratio_test.absorb_collect_sparse=false` reaches the carry's support walks"
    );
    let sol = solve_arm(&load("80bau3b.mps"), false, |_| {});
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(
        sol.absorb_sparse_candidate_walks, 0,
        "the walk must never report a decided call"
    );
}

#[test]
fn the_sparse_collection_is_bit_identical_to_the_walk() {
    for name in FIXTURES {
        let lp = load(name);
        let carry = solve_arm(&lp, false, |_| {});
        assert_eq!(carry.status, Status::Optimal, "{name}: the walk must solve");
        let on = solve_arm(&lp, true, |_| {});
        assert_bit_identical(name, &carry, &on);
        assert_eq!(
            carry.absorb_sparse_candidate_walks + carry.absorb_standing_walks,
            0
        );
        if BOXED.contains(name) {
            assert!(
                on.absorb_sparse_candidate_walks + on.absorb_standing_walks > 0,
                "{name}: the sparse candidate collection never walked candidates — the gate would be vacuous"
            );
        }
    }
}

#[test]
fn the_sparse_collection_holds_under_devex_and_the_gather_sweep() {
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
fn the_sparse_collection_holds_on_a_wide_boxed_root() {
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
        on.absorb_sparse_candidate_walks > 0,
        "{name}: the sparse candidate collection walked candidates on none of {} pivots' ratio tests — the wide \
         boxed regime should collect on most",
        on.iters
    );
}
