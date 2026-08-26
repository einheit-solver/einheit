//! **The dual loop keeps dual feasibility (#1704).**
//!
//! A dual simplex's guarantee is monotone dual-objective progress on a dual-feasible basis. The
//! carry's dual ratio test priced every eligible candidate at `|d̄_j / s·α_pj|`, so a nonbasic
//! whose reduced cost had already crossed its sign (a dual infeasibility — Harris/BFRT band
//! members the previous step overshot, drift between refactorizes) read as a *feasible* candidate
//! the same distance on the other side; a step that passed it doubled the infeasibility. On
//! dano3mip's presolved shape (13,218 implied `[0, 1000]` boxes on zero-cost flow columns —
//! more breakpoints per row, more passes per seed) 1e-7 seeds amplified to `0.17` across
//! thousands of columns, the working objective stopped being monotone, and the solve ran to the
//! 1,000,000-iteration cap where HiGHS's dual walks the same model in 66k pivots. The repair is
//! the same one HiGHS runs: a wrong-signed
//! reduced cost is a **zero** breakpoint (it blocks at once and enters first —
//! `dual_breakpoint_tests` in `simplex/mod.rs` pins that in-code); a wrong-signed *entering*
//! variable takes a zero dual step and a cost shift; every from-scratch recompute flips boxed
//! wrong-signed nonbasics and shifts one-sided ones. Shifts ride the perturbation record and are
//! stripped with it, the primal cleanup re-optimizing at the true costs.
//!
//! * **DIR-1** ([`dano3mip_presolved_shape_converges`], slow, `#[ignore]`): the incident — the
//!   Mészáros dano3mip in the shipped configuration (presolve ON) must reach `Optimal 576.2316`
//!   inside 200k pivots. Against the carry it is `IterationLimit` at 1,000,000.
//! * **DIR-2** ([`repairs_fire_and_the_optimum_stands`]): non-vacuity on a shipped fixture — the
//!   repairs must fire on a boxed Netlib cell (the counters are non-zero) while the optimum is
//!   the published one and the returned status is `Optimal`.

mod common;

use common::{assert_close_rel, assert_feasible_and_consistent_rel, find_in_cache, fixture};
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Driver, EdgeWeightMode, Options, PresolveMode, solve};
use einheit_lp::solution::Status;

/// **DIR-1.** dano3mip presolve ON (the shipped default) converges to the field's value.
/// `cargo nextest run --run-ignored all -E 'test(dano3mip_presolved_shape_converges)'`.
#[test]
#[ignore = "slow cache-resident Meszaros LP (dano3mip); nightly --run-ignored all"]
fn dano3mip_presolved_shape_converges() {
    let Some(path) = find_in_cache("meszaros/misc", "dano3mip.mps") else {
        panic!(
            "dano3mip.mps not found in the test instance cache — run `cargo run -p einheit-lp \
             --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
    };
    let text = std::fs::read_to_string(&path).expect("read dano3mip");
    let lp = parse_mps(&text).expect("dano3mip must parse");
    let sol = solve(
        &lp,
        &Options {
            max_iters: 200_000,
            ..Options::default()
        },
    );
    assert_eq!(
        sol.status,
        Status::Optimal,
        "dano3mip presolve ON must converge (carry: IterationLimit at 1M, #1704) — got {:?} after {} iters",
        sol.status,
        sol.iters
    );
    assert!(
        (sol.objective - 576.231_620_27).abs() <= 1e-6 * 576.23,
        "dano3mip optimum {} vs the field's 576.2316202745",
        sol.objective
    );
}

/// **DIR-2.** Non-vacuity on shipped fixtures: the repairs fire on ordinary Netlib cells (the
/// maintained duals drift wrong-signed on every non-trivial dual solve, not only on dano3mip),
/// while the optimum stays the published one and the returned point is feasible. A build that
/// never repaired anything would read zeros here — that is the vacuous-fix failure this pins.
#[test]
fn repairs_fire_and_the_optimum_stands() {
    for (name, published) in [
        ("25fv47.mps", 5_501.845_888_286_836),
        ("greenbea.mps", -72_555_248.129_846_02),
    ] {
        let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
        let sol = solve(
            &lp,
            &Options {
                driver: Driver::Dual,
                edge_weight: EdgeWeightMode::DualSteepestEdge,
                presolve: PresolveMode::Off,
                ..Options::default()
            },
        );
        assert_eq!(sol.status, Status::Optimal, "{name}: must solve Optimal");
        assert_close_rel(
            sol.objective,
            published,
            1e-6,
            &format!("{name}: objective"),
        );
        assert_feasible_and_consistent_rel(&lp, &sol);
        let repairs =
            sol.dual_entering_cost_shifts + sol.dual_recompute_flips + sol.dual_recompute_shifts;
        assert!(
            repairs > 0,
            "{name}: no dual-infeasibility repair fired — the mechanism is not reaching the loop \
             (entering shifts {}, recompute flips {}, recompute shifts {})",
            sol.dual_entering_cost_shifts,
            sol.dual_recompute_flips,
            sol.dual_recompute_shifts
        );
    }
}
