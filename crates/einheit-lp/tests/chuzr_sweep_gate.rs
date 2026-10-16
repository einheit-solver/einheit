//! **maintained dual CHUZR sweep — correctness gate.** With [`Options::chuzr_sweep`] at
//! [`ChuzrSweep::Maintained`], the dual leaving-row choice's full `0..m` scan reads a maintained
//! per-row violation array beside the edge weight (one pass over two sequential arrays, the taboo
//! masks hoisted onto the winner) instead of gathering `basis → x, lo, hi` per row. The lever's
//! whole claim is **byte-identity**: one cached signed gap reproduces the gather sweep's exact
//! `(viol, at, delta)` triple, the same strict-`>` argmax runs over the same floats in the same
//! order, and a masked winner falls back to the per-row-checked scan. The gate therefore asserts
//! **bit-equality** (objective bits, iteration counts, refactorize counts, every `x`), not merely
//! same-optimum; the debug-build differential inside `dual_choose_leaving` pins any stale cached
//! gap to the exact step across the whole run.
//!
//! Non-vacuity is the guard-only counter [`Solution::chuzr_maintained_scans`] (`on > 0 && off == 0`),
//! and the route pin is [`Solution::chuzr_set_scans`]`== 0` on both arms — the sweep, not the
//! candidate set, must be the path under test. Both arms are named explicitly — `Gather` is the
//! pre-flip carry and the off-switch, `Maintained` the default since
//! ADR 0075 (the maintained-violation CHUZR sweep is the shipped default)
//! — so the gate reads the same two configurations whatever the compiled default. The hoisted
//! taboo test's masked-winner case is
//! pinned at the mechanism inside the crate (`chuzr_sweep_taboo_tests`); here its counter is
//! asserted at zero on a run with no taboo traffic so a spurious rescan cannot hide. Wall says
//! nothing here — the Tempo ABBA lives in the `chuzr-sweep-maintained-viol` experiment.

mod common;

use common::{find_in_cache, fixture};
use einheit_lp::simplex::{ChuzrSweep, EdgeWeightMode, Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

/// Solve with the sweep shape pinned (presolve off so the roster models are solved as-is).
///
/// **`slipstream_route: false` is load-bearing**: since
/// ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried)
/// the route may engage the candidate set on a large model, and a solve on the set arm never
/// runs the sweep at all — the gate would then compare two identical set-arm solves. Pinning the
/// route off (with `chuzr_set` at its `false` default) puts every cell on the sweep path.
fn solve_arm(lp: &Lp, sweep: ChuzrSweep, edge_weight: EdgeWeightMode) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        slipstream_route: false,
        chuzr_sweep: sweep,
        edge_weight,
        ..Options::default()
    };
    solve(lp, &opts)
}

#[track_caller]
fn assert_bit_identical(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert_eq!(
        carry.objective.to_bits(),
        lever.objective.to_bits(),
        "{name}: objective bits diverged — the maintained sweep picked a different leaving row"
    );
    assert_eq!(
        carry.iters, lever.iters,
        "{name}: iteration counts diverged"
    );
    assert_eq!(
        carry.refactorizes, lever.refactorizes,
        "{name}: refactorize counts diverged"
    );
    for (i, (a, b)) in carry.x.iter().zip(&lever.x).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: x[{i}] diverged bitwise");
    }
}

/// The two arms on one model: bit-identical, the sweep path on both (`chuzr_set_scans == 0`),
/// the maintained counter a guard-only observable.
#[track_caller]
fn gate(name: &str, lp: &Lp, edge_weight: EdgeWeightMode) -> Solution {
    let carry = solve_arm(lp, ChuzrSweep::Gather, edge_weight);
    let lever = solve_arm(lp, ChuzrSweep::Maintained, edge_weight);
    assert_bit_identical(name, &carry, &lever);
    assert_eq!(
        carry.chuzr_set_scans + lever.chuzr_set_scans,
        0,
        "{name}: a solve took the candidate-set arm — the sweep was not the path under test"
    );
    assert_eq!(
        carry.chuzr_maintained_scans, 0,
        "{name}: the gather carry must never run the maintained sweep"
    );
    assert_eq!(
        carry.chuzr_taboo_rescans + lever.chuzr_taboo_rescans,
        0,
        "{name}: a taboo rescan fired on a run with no taboo traffic"
    );
    lever
}

/// **Byte-identity + non-vacuity, fast roster, DSE.** The maintained sweep must reproduce the
/// carry to the bit AND have genuinely scanned (the guard-only counter, summed over the roster
/// so a cell the dual solves in zero CHUZR calls cannot make the pass vacuous).
#[test]
fn maintained_sweep_is_bit_identical_on_the_fast_roster() {
    let mut fired = 0;
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps", "sections.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let lever = gate(name, &lp, EdgeWeightMode::DualSteepestEdge);
        fired += lever.chuzr_maintained_scans;
    }
    assert!(
        fired > 0,
        "the maintained sweep never fired across the roster — the bit-equality pass is vacuous \
         (two identical carries agreeing)"
    );
}

/// **The Dantzig shape.** Without edge weights the score is the raw violation `|d|`, the
/// `DSE = false` monomorphization of the scan — a separate arm, so it is gated separately.
#[test]
fn maintained_sweep_is_bit_identical_under_dantzig() {
    let mut fired = 0;
    for name in ["afiro.mps", "adlittle.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        fired += gate(name, &lp, EdgeWeightMode::DualDantzig).chuzr_maintained_scans;
    }
    assert!(fired > 0, "the Dantzig arm never ran the maintained sweep");
}

/// **Default pin + the off-switch + the route leaves the sweep alone.** `Options::chuzr_sweep`
/// ships as [`ChuzrSweep::Maintained`] —
/// ADR 0075 (the maintained-violation CHUZR sweep is the shipped default)
/// — so a no-flag solve on a model the route declines (adlittle — small, dense) runs the
/// maintained sweep, not the candidate set; `Gather` — `lp.simplex.method.dual.row_choice.sweep = "gather"` — is the
/// off-switch that reaches the pre-flip carry and runs zero maintained scans; and the two are
/// bit-identical with the slipstream route ARMED (the shipped configuration): naming the sweep
/// shape does not disturb the route, and the route does not disturb the sweep.
#[test]
fn the_default_is_maintained_and_gather_is_the_off_switch() {
    assert_eq!(
        Options::default().chuzr_sweep,
        ChuzrSweep::Maintained,
        "ADR 0075 (the maintained-violation CHUZR sweep is the shipped default) — if this is Gather the promotion was reverted"
    );
    let lp = parse_mps(&fixture("adlittle.mps")).expect("parse fixture");
    let default_arm = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    assert!(
        default_arm.chuzr_maintained_scans > 0,
        "the no-flag binary must run the maintained sweep — the default did not take"
    );
    assert_eq!(
        default_arm.chuzr_set_scans, 0,
        "the shipped route must decline adlittle — it is small and dense"
    );
    let off_switch = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            chuzr_sweep: ChuzrSweep::Gather,
            ..Options::default()
        },
    );
    assert_eq!(
        off_switch.chuzr_maintained_scans, 0,
        "`--set lp.simplex.method.dual.row_choice.sweep=gather` must reach the pre-flip carry"
    );
    assert_eq!(
        off_switch.chuzr_set_scans, 0,
        "naming the sweep shape pinned the route on"
    );
    assert_bit_identical("adlittle-off-switch", &default_arm, &off_switch);
}

/// **Hard tier** — long solves with refactorizes, phase-1 bound flips, DSE re-chooses, BFRT
/// folds, and the debug differential after every scan. The taboo-rescan counter is *reported*,
/// not pinned at zero, because greenbea is the DSE bogus-Farkas cell that taboos rows — where
/// it fires, the fall-back is on the byte-identity line. Slow; nightly `--run-ignored all`.
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn maintained_sweep_holds_bit_identity_at_scale() {
    for name in ["greenbea.mps", "25fv47.mps", "80bau3b.mps", "degen3.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let carry = solve_arm(&lp, ChuzrSweep::Gather, EdgeWeightMode::DualSteepestEdge);
        let lever = solve_arm(
            &lp,
            ChuzrSweep::Maintained,
            EdgeWeightMode::DualSteepestEdge,
        );
        assert_eq!(lever.status, Status::Optimal, "{name}");
        assert_bit_identical(name, &carry, &lever);
        assert_eq!(
            carry.chuzr_set_scans + lever.chuzr_set_scans,
            0,
            "{name}: set arm ran"
        );
        assert!(
            lever.chuzr_maintained_scans > 0,
            "{name}: the maintained sweep did not run"
        );
        eprintln!(
            "{name}: {} maintained scans, {} taboo rescans",
            lever.chuzr_maintained_scans, lever.chuzr_taboo_rescans
        );
    }
}

/// **The probe pool** — the test cache's larger instances (`fetch_test_instances`: the dense
/// fastxgemm root LP the lever is sized on, pilot87, csched007, and three mid-size Netlib
/// models), on the sweep path with presolve ON (the tier's configuration), so the identity claim
/// is checked on the shapes whose wall it is meant to move. Absent cache ⇒ skip with a note (a
/// coverage-claim gate would fail instead; this gate's coverage claim is the fixture rosters
/// above). Nightly `--run-ignored all`.
#[test]
#[ignore = "large cached instances; nightly --run-ignored all"]
fn maintained_sweep_holds_bit_identity_on_the_probe_pool() {
    let pool = [
        ("node-lp-work", "fastxgemm-n2r6s0t2_root.mps"),
        ("netlib", "pilot87.mps"),
        ("thicket-stripped", "csched007.mps"),
        ("instances", "sctap2.mps"),
        ("instances", "ship08l.mps"),
        ("instances", "czprob.mps"),
    ];
    for (sub, name) in pool {
        let Some(path) = find_in_cache(sub, name) else {
            eprintln!("skip {sub}/{name}: not in the test cache");
            continue;
        };
        let text = std::fs::read_to_string(&path).expect("read cached instance");
        let lp = parse_mps(&text).expect("parse cached instance");
        let arm = |sweep| {
            solve(
                &lp,
                &Options {
                    slipstream_route: false,
                    chuzr_sweep: sweep,
                    ..Options::default()
                },
            )
        };
        let carry = arm(ChuzrSweep::Gather);
        let lever = arm(ChuzrSweep::Maintained);
        assert_eq!(lever.status, Status::Optimal, "{name}");
        assert_bit_identical(name, &carry, &lever);
        assert!(
            lever.chuzr_maintained_scans > 0,
            "{name}: the maintained sweep did not run"
        );
    }
}
