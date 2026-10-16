//! **The lean merit-cutoff list — correctness gate.** With [`Options::chuzr_list_lean`] on, the
//! dual leaving-row choice's list (ADR 0094 (the dual leaving-row choice reads a merit-cutoff list)) is kept three ways cheaper, each byte-identical:
//! an `x_B` or weight epoch **refreshes** the list under its current cutoff (the gap sweep and
//! the refill, no re-selection), falling back to the full rebuild only when nothing reaches it;
//! the rows **tied at the cutoff** are kept lowest-index first up to the keep, never all; and the
//! positive-edge **band's** compatible rows sit in a reserve sorted by merit that the scan walks
//! only as far as `psi` times the list's best. The claim is byte-identity with the list — and
//! so with the maintained sweep — so the gate asserts bit-equality (objective bits, iteration
//! counts, refactorize counts), and the debug-build differential inside `dual_choose_leaving`
//! re-derives the sweep's pick beside every lean pick on every fixture.
//!
//! * **MLL-1** ([`the_lean_list_is_on_by_default_and_the_plain_list_never_refreshes`]): the
//!   compiled default is the lean list (ADR 0097 (the merit-cutoff list refreshes at an epoch, keeps its ties by index and its band in a reserve)); the plain list is still reachable and never
//!   refreshes.
//! * **MLL-2** ([`the_lean_list_is_bit_identical_to_the_list`]): on every fixture the lean arm
//!   returns the list's bits.
//! * **MLL-3** ([`the_lean_list_holds_under_the_gather_sweep_and_devex`]): the same against the
//!   other sweep shape and under the Devex pricer.
//! * **MLL-4** ([`an_epoch_refreshes_the_list_on_a_cell_with_a_cutoff`]): on `scagr7-2r-432`
//!   (from the test instance cache; presolve on, the seat's view) the lean list is exact and
//!   the refresh served its epochs — the mechanism proper, which the committed fixtures are too
//!   small to reach (no epoch while a cutoff is set), so the file cannot pass on a lean list
//!   whose refresh never ran.
//! * **MLL-5** ([`tied_compatible_rows_at_the_cutoff_stay_reachable`]): on `scsd8-2r-432` (from
//!   the test instance cache) the lean list is exact. The pin for the one hole the first build
//!   had: the tied rows at the cutoff were kept lowest-index first and the excluded ones dropped,
//!   but the positive-edge pick is the lowest-index compatible row at the top compatible merit,
//!   which need not be among the lowest indices overall — the excluded tied compatible rows now
//!   go to the reserve at the cutoff. Before the fix the lean list took 1,916 pivots here against
//!   the list's 1,927, and atlanta-ip, sorrell3 and bab2 moved likewise.
//! * **MLL-6** ([`the_tied_overflow_reads_no_compatibility_without_positive_edge`]): with
//!   positive edge off, a rebuild whose tied rows overflow the keep must not read the
//!   compatibility array — it is empty then, and the read was an out-of-bounds access (a debug
//!   panic, undefined behaviour in release). The model is built in code: a thousand rows all
//!   violated by the same amount at the slack basis, so every infeasible row ties at the cutoff.

mod common;

use common::{find_in_cache, fixture};
use einheit_lp::simplex::{ChuzrSweep, EdgeWeightMode, Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense};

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

fn solve_arm(lp: &Lp, lean: bool, extra: impl FnOnce(&mut Options)) -> Solution {
    let mut opts = Options {
        chuzr_list_lean: lean,
        ..base()
    };
    extra(&mut opts);
    solve(lp, &opts)
}

#[track_caller]
fn assert_bit_identical(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert_eq!(
        carry.objective.to_bits(),
        lever.objective.to_bits(),
        "{name}: objective bits diverged — the lean list picked a different leaving row"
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

/// **MLL-1.** Promoted 2026-09-14 (ADR 0097 (the merit-cutoff list refreshes at an epoch, keeps its ties by index and its band in a reserve)): the lean list is the DEFAULT, and ADR 0094 (the dual leaving-row choice reads a merit-cutoff list)'s list
/// as it was is what now needs the off switch; it is still reachable, still bit-identical, and
/// never refreshes.
#[test]
fn the_lean_list_is_on_by_default_and_the_plain_list_never_refreshes() {
    assert!(
        Options::default().chuzr_list_lean,
        "the merit-cutoff list is kept lean by default (Tempo 0.9924, ADR 0097 (the merit-cutoff list refreshes at an epoch, keeps its ties by index and its band in a reserve)); \
         `--set lp.simplex.method.dual.row_choice.lean_list=false` is the off switch"
    );
    let sol = solve_arm(&load("25fv47.mps"), false, |_| {});
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(
        sol.chuzr_list_refreshes, 0,
        "the plain list must never serve an epoch by a refresh"
    );
}

/// **MLL-2.** Bit-identical to the plain list on every fixture.
#[test]
fn the_lean_list_is_bit_identical_to_the_list() {
    for name in FIXTURES {
        let lp = load(name);
        let carry = solve_arm(&lp, false, |_| {});
        assert_eq!(carry.status, Status::Optimal, "{name}: the list must solve");
        let lean = solve_arm(&lp, true, |_| {});
        assert_bit_identical(name, &carry, &lean);
        assert_eq!(carry.chuzr_list_refreshes, 0);
    }
}

/// A cell from the test instance cache, or `None` (a skip) when the cache does not hold it and
/// `EINHEIT_GATE_REQUIRE_INSTANCES` is unset.
fn cache_lp(name: &str) -> Option<Lp> {
    let Some(path) = find_in_cache("meszaros/stochlp", &format!("{name}.mps")) else {
        let note = format!(
            "meszaros/stochlp/{name}.mps not found in the test instance cache — run \
             `cargo run -p einheit-lp --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("{note}; skipping");
        return None;
    };
    Some(
        parse_mps(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}")))
            .unwrap_or_else(|e| panic!("{name} must parse: {e:?}")),
    )
}

/// The seat's own view: presolve on, the route off — what the scans and the ABBAs run.
fn seat(lean: bool) -> Options {
    Options {
        chuzr_list_lean: lean,
        slipstream_route: false,
        ..Options::default()
    }
}

/// **MLL-4.** On a cell whose epochs meet a set cutoff, the lean list is exact and the refresh
/// served those epochs.
#[test]
fn an_epoch_refreshes_the_list_on_a_cell_with_a_cutoff() {
    let Some(lp) = cache_lp("scagr7-2r-432") else {
        return;
    };
    let carry = solve(&lp, &seat(false));
    let lean = solve(&lp, &seat(true));
    assert_bit_identical("scagr7-2r-432", &carry, &lean);
    assert!(
        lean.chuzr_list_refreshes > 0,
        "the refresh must serve at least one epoch on scagr7-2r-432 (it served 154 when pinned)"
    );
    assert!(
        lean.chuzr_list_rebuilds < carry.chuzr_list_rebuilds,
        "the refresh must replace full rebuilds, not add to them"
    );
}

/// **MLL-5.** The tied compatible rows at the cutoff stay reachable: exact on `scsd8-2r-432`.
#[test]
fn tied_compatible_rows_at_the_cutoff_stay_reachable() {
    let Some(lp) = cache_lp("scsd8-2r-432") else {
        return;
    };
    let carry = solve(&lp, &seat(false));
    let lean = solve(&lp, &seat(true));
    assert_bit_identical("scsd8-2r-432", &carry, &lean);
    assert!(lean.chuzr_list_refreshes > 0);
}

/// **MLL-3.** The same under the gather sweep and under Devex (a framework reset rewrites every
/// weight, which the lean list must serve as a refresh or a rebuild, never a stale list).
#[test]
fn the_lean_list_holds_under_the_gather_sweep_and_devex() {
    for name in ["80bau3b.mps", "degen3.mps", "node-lp-mcsched-s0-d10.mps"] {
        let lp = load(name);
        let gather = |o: &mut Options| o.chuzr_sweep = ChuzrSweep::Gather;
        let carry = solve_arm(&lp, false, gather);
        let lean = solve_arm(&lp, true, gather);
        assert_bit_identical(&format!("{name} (gather sweep)"), &carry, &lean);
        let devex = |o: &mut Options| o.edge_weight = EdgeWeightMode::DualDevex;
        let carry = solve_arm(&lp, false, devex);
        let lean = solve_arm(&lp, true, devex);
        assert_bit_identical(&format!("{name} (Devex)"), &carry, &lean);
    }
}

/// `min Σ x_j  s.t.  x_j ≥ 1  (j < n)`, one row per column. At the slack basis every row is
/// violated by exactly 1 and every dual steepest-edge weight is 1, so all `n` infeasible rows
/// share one merit: the list's rebuild selects a cutoff (`n` is past its 500-row floor) and every
/// row ties at it, `n − keep` of them past the keep.
fn tied_rows_lp(n: usize) -> Lp {
    Lp {
        name: "tied-rows".into(),
        sense: Sense::Minimize,
        obj: vec![1.0; n],
        obj_offset: 0.0,
        col_ptr: (0..=n).collect(),
        row_idx: (0..n).collect(),
        val: vec![1.0; n],
        col_lower: vec![0.0; n],
        col_upper: vec![f64::INFINITY; n],
        row_lower: vec![1.0; n],
        row_upper: vec![f64::INFINITY; n],
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..n).map(|i| format!("r{i}")).collect(),
    }
}

/// **MLL-6.** Positive edge off: the lean refill leaves the (empty) compatibility array alone
/// when the tied rows overflow the keep, and the solve reaches the optimum. Positive edge on is
/// the control — the same model, the array allocated, the same optimum.
#[test]
fn the_tied_overflow_reads_no_compatibility_without_positive_edge() {
    let n = 1000;
    let lp = tied_rows_lp(n);
    for pe_on in [false, true] {
        let sol = solve_arm(&lp, true, |o| o.dual.positive_edge.enabled = pe_on);
        assert_eq!(
            sol.status,
            Status::Optimal,
            "positive edge {pe_on}: must solve"
        );
        assert!(
            (sol.objective - n as f64).abs() <= 1e-9 * n as f64,
            "positive edge {pe_on}: objective {} against {n}",
            sol.objective
        );
        assert!(
            sol.chuzr_list_cutoff_rebuilds > 0,
            "positive edge {pe_on}: the rebuild must select a cutoff, or the tied rows never \
             overflow the keep and this arm tests nothing"
        );
    }
}
