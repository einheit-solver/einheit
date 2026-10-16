//! **The merit-cutoff CHUZR list — correctness gate.** With [`Options::chuzr_cutoff_list`] on,
//! the dual leaving-row choice keeps a short list of the rows whose merit `viol²/w` reaches a
//! cutoff (the top `max(500, 0.1%)` of the infeasible rows at the last rebuild), re-checks touched
//! rows against it as they change, and rebuilds from all rows when the list runs out — the same
//! approach as HiGHS's leaving-row list. The lever's whole claim is **byte-identity** with the
//! maintained sweep: every row at or above the cutoff is a member, so a member at or above it is
//! the global strict-`>` argmax, and ties fall to the lowest index as the ascending sweep's do.
//! The gate therefore asserts **bit-equality** (objective bits, iteration counts, refactorize
//! counts), not merely same-optimum; the debug-build differential inside `dual_choose_leaving`
//! pins any divergence to the exact step across the whole suite.
//!
//! * **MCL-1** ([`the_list_is_on_by_default_and_the_sweep_never_scans_it`]): the compiled default
//!   is the list (ADR 0094 (the dual leaving-row choice reads a merit-cutoff list)); the sweep arm is still reachable and its list counters read `0`.
//! * **MCL-2** ([`the_list_is_bit_identical_to_the_sweep`]): on every fixture the list arm returns
//!   the sweep's bits and makes exactly as many choices as the carry's sweep (on the list, or on
//!   the sweep while the list is dense — a fixture with dense entering columns never leaves that
//!   mode, by design); across the set the list chooses, and leads the choice on at least one.
//! * **MCL-3** ([`the_cutoff_engages_on_a_model_with_many_infeasible_rows`]): at least one fixture
//!   drives the mechanism proper — a rebuild that sets a positive cutoff — rather than the
//!   exact-infeasible-set fallback below the sparse threshold; without this the file would pass on
//!   a list that never cut anything.
//! * **MCL-4** ([`the_list_holds_under_the_gather_sweep_and_devex`]): the list is exact against the
//!   other sweep shape and under the Devex pricer (a framework reset rewrites every weight, which
//!   the list must see as a rebuild).
//! * **MCL-5** ([`a_degenerate_pivots_weight_update_queues_its_rows`]): on `scagr7-2r-432` (from
//!   the test instance cache) the list is exact. The pin for the one hole the first build had: a
//!   degenerate pivot moves no basic value, so the fold notes nothing, while the edge-weight
//!   update still changes the touched rows' merits — before the weight touch the list took 3,154
//!   pivots against the sweep's 3,146 here, and stormg2-125 and sing326 moved likewise.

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
    // Not the qap10 root: 14k pivots in dense mode on 1.8k rows — three seconds in release and
    // past nextest's 60 s wall in the debug build with the differential, for a solve the list
    // never leads. sct2 and mcsched cover the node roots; 80bau3b, degen3 and mcsched engage
    // the cutoff.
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

fn solve_arm(lp: &Lp, list: bool) -> Solution {
    solve(
        lp,
        &Options {
            chuzr_cutoff_list: list,
            ..base()
        },
    )
}

#[track_caller]
fn assert_bit_identical(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert_eq!(
        carry.objective.to_bits(),
        lever.objective.to_bits(),
        "{name}: objective bits diverged — the list arm picked a different leaving row"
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

/// **MCL-1.** Promoted 2026-09-13: the list is the DEFAULT, and the maintained sweep is what
/// now needs a flag. The sweep is still reachable (`lp.simplex.method.dual.row_choice.cutoff_list = false`) and is still what the
/// list is measured against, so this case keeps both halves — it just swapped which is default.
#[test]
fn the_list_is_on_by_default_and_the_sweep_never_scans_it() {
    assert!(
        Options::default().chuzr_cutoff_list,
        "the dual leaving-row choice reads the merit-cutoff list by default (Tempo 0.9586, \
         ADR 0094 (the dual leaving-row choice reads a merit-cutoff list)); `--set lp.simplex.method.dual.row_choice.cutoff_list=false` is the off switch"
    );
    let sol = solve_arm(&load("25fv47.mps"), false);
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(
        sol.chuzr_list_scans, 0,
        "the sweep arm must never scan the list"
    );
    assert_eq!(
        sol.chuzr_list_rebuilds, 0,
        "the sweep arm must never build the list"
    );
    assert!(
        sol.chuzr_maintained_scans > 0,
        "vacuous: the sweep arm ran no maintained sweep, so the list had nothing to be identical to"
    );
    let promoted = solve_arm(&load("25fv47.mps"), true);
    assert!(
        promoted.chuzr_list_scans > 0,
        "the promoted default must actually choose on the list, or the flip is cosmetic"
    );
}

/// **MCL-2.**
#[test]
fn the_list_is_bit_identical_to_the_sweep() {
    let mut list_led = 0usize;
    let mut list_scans = 0u64;
    for name in FIXTURES {
        let lp = load(name);
        let carry = solve_arm(&lp, false);
        let lever = solve_arm(&lp, true);
        assert_bit_identical(name, &carry, &lever);
        // A fixture whose entering columns are dense (afiro, the tiny ones) runs the sweep for the
        // whole solve under the list arm — by design, not by an unrouted lever; the file's
        // non-vacuity is carried by the fixtures the list does lead, below.
        list_scans += lever.chuzr_list_scans;
        // Every choice the carry's sweep made, the lever made too — on the list, or on the
        // sweep while the list was dense for a rebuild (a tiny model's list is a fifth of its
        // rows at once). The set arm never runs under the list arm.
        assert_eq!(
            lever.chuzr_set_scans, 0,
            "{name}: the candidate set ran under the list arm"
        );
        assert_eq!(
            lever.chuzr_list_scans + lever.chuzr_maintained_scans,
            carry.chuzr_maintained_scans,
            "{name}: the lever made a different number of leaving-row choices than the carry"
        );
        if lever.chuzr_list_scans > lever.chuzr_maintained_scans {
            list_led += 1;
        }
    }
    // A small model's list is a fifth of its rows almost at once, so every fixture here runs
    // dense for part of its solve; what the file must not pass on is a list that never carries
    // the choice. On at least one fixture the list makes more choices than the sweep.
    assert!(
        list_scans > 0,
        "the list arm never chose a row on any fixture — a bit-equal pass with the lever unrouted \
         is two carries agreeing"
    );
    assert!(
        list_led > 0,
        "on no fixture did the list make more choices than the dense-mode sweep: the list's own \
         scan never carried a solve"
    );
}

/// **MCL-3.** The complement without which MCL-2 proves only the exact-infeasible-set fallback.
#[test]
fn the_cutoff_engages_on_a_model_with_many_infeasible_rows() {
    let mut engaged = Vec::new();
    for name in FIXTURES {
        let lever = solve_arm(&load(name), true);
        if lever.chuzr_list_cutoff_rebuilds > 0 {
            engaged.push((
                *name,
                lever.chuzr_list_cutoff_rebuilds,
                lever.chuzr_list_rebuilds,
            ));
        }
    }
    assert!(
        !engaged.is_empty(),
        "no fixture drove a rebuild with a positive cutoff: every solve stayed below the sparse \
         threshold (max(500, m/100) infeasible rows), so the cutoff mechanism was never exercised"
    );
}

/// **MCL-4.**
#[test]
fn the_list_holds_under_the_gather_sweep_and_devex() {
    // Two Netlib fixtures, not the qap10 root: the debug build re-derives the sweep's decision
    // beside every list choice, and the root's 14k pivots on 1.8k rows put this case past
    // nextest's 60 s wall in CI. The root is covered by MCL-2 and MCL-3 on the default shapes.
    for name in ["25fv47.mps", "greenbea.mps"] {
        let lp = load(name);
        for (label, opts) in [
            (
                "gather",
                Options {
                    chuzr_sweep: ChuzrSweep::Gather,
                    ..base()
                },
            ),
            (
                "devex",
                Options {
                    edge_weight: EdgeWeightMode::DualDevex,
                    ..base()
                },
            ),
        ] {
            let carry = solve(&lp, &opts);
            let lever = solve(
                &lp,
                &Options {
                    chuzr_cutoff_list: true,
                    ..opts
                },
            );
            assert_bit_identical(&format!("{name} ({label})"), &carry, &lever);
            assert!(
                lever.chuzr_list_scans > 0,
                "{name} ({label}): the list never chose"
            );
        }
    }
}

/// **MCL-5.** The mechanism pin: a per-pivot weight update must queue its rows for the cutoff
/// check even when the pivot moved no basic value. Read from the test instance cache (populated
/// by `cargo run -p einheit-lp --example fetch_test_instances`), skipped with a note when absent
/// — or failed under `EINHEIT_GATE_REQUIRE_INSTANCES`, the certification tier's arm.
#[test]
fn a_degenerate_pivots_weight_update_queues_its_rows() {
    let Some(path) = find_in_cache("meszaros/stochlp", "scagr7-2r-432.mps") else {
        let note = "meszaros/stochlp/scagr7-2r-432.mps not found in the test instance cache — run \
                    `cargo run -p einheit-lp --example fetch_test_instances` (or set \
                    EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read scagr7-2r-432"))
        .expect("scagr7-2r-432 must parse");
    // Presolve on: the seat's own view, and the one the divergence was read on.
    let opts = Options {
        slipstream_route: false,
        ..Options::default()
    };
    let carry = solve(&lp, &opts);
    let lever = solve(
        &lp,
        &Options {
            chuzr_cutoff_list: true,
            ..opts
        },
    );
    assert_eq!(carry.status, Status::Optimal);
    assert_bit_identical("scagr7-2r-432", &carry, &lever);
    assert!(
        lever.chuzr_list_cutoff_rebuilds > 0,
        "vacuous: the cutoff never engaged on scagr7-2r-432, so the degenerate-pivot case was \
         not exercised"
    );
}
