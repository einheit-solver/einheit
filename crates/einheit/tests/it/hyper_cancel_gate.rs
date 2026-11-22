//! **The hyper-sparse cancel — correctness gate.** The lever (`SparseLu::set_hyper_cancel` /
//! `lp.simplex.solves.hyper.cancel = F | "off"`) lets every input-sparse FTRAN and BTRAN attempt the reachability pass
//! under a budget of `F·m` marked steps and fall back to the dense sweep when the closure turns
//! out dense, and drops the chain/class density estimates that gated the sparse path. Two
//! properties must hold whatever the budget does:
//!
//! * **Same optimum, any budget** — the cancel only chooses *which* of two arithmetically
//!   equivalent paths computes a solve. A budget so small that almost every sparse attempt is
//!   cancelled (`1e-6`, the 16-step floor) and a budget so large nothing is cancelled (`1.0`) must
//!   both land the published optimum of the two Netlib fixtures that ship with the crate, and so
//!   must the disarmed carry.
//! * **Non-vacuity** — the forced arm reports `hyper_cancels > 0` (the cancel fired and the dense
//!   fallback ran); the disarmed carry reports exactly `0`, and so does the `1.0` arm on these
//!   fixtures (no closure exceeds `m`).
//!
//! The arms solve with presolve off and the crate's own `SparseLu`, through the same composition
//! `solve_bench` uses, so the routing under test is the one the dual loop pays.

use einheit::lp::basis::SparseLu;
use einheit::lp::pricing::Devex;
use einheit::lp::simplex::{Options, PresolveMode, solve_with_pricing};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;

use crate::common;
use common::fixture;

/// Published Netlib optima (the same anchors the behaviour-identity goldens use).
const FIXTURES: &[(&str, f64)] = &[
    ("greenbea.mps", -7.255_524_812_984_587e7),
    ("25fv47.mps", 5.501_845_888_3e3),
];

fn solve(name: &str, cancel: Option<f64>) -> (Status, f64, u64) {
    let lp = parse_mps(&fixture(name)).expect("fixture parses");
    let m = lp.num_rows();
    let basis = SparseLu::new(m);
    basis.set_hyper_cancel(cancel);
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve_with_pricing(&lp, &opts, basis, Devex::new());
    (sol.status, sol.objective, sol.hyper_cancels)
}

/// **Same optimum under a forcing budget, an idle budget and the carry; the cancel fires only
/// where it can.**
#[test]
fn every_budget_lands_the_published_optimum_and_only_the_forcing_one_cancels() {
    for &(name, published) in FIXTURES {
        let (st_off, obj_off, cancels_off) = solve(name, None);
        let (st_idle, obj_idle, cancels_idle) = solve(name, Some(1.0));
        let (st_force, obj_force, cancels_force) = solve(name, Some(1e-6));
        for (arm, st, obj) in [
            ("carry", st_off, obj_off),
            ("idle", st_idle, obj_idle),
            ("forced", st_force, obj_force),
        ] {
            assert_eq!(st, Status::Optimal, "{name} / {arm}");
            assert!(
                ((obj - published) / published).abs() < 1e-7,
                "{name} / {arm}: {obj} is not the published {published}"
            );
        }
        assert_eq!(cancels_off, 0, "{name}: the carry never cancels");
        assert_eq!(
            cancels_idle, 0,
            "{name}: a budget of m marked steps cannot be exceeded"
        );
        assert!(
            cancels_force > 0,
            "{name}: the 16-step floor must cancel some sparse attempt (non-vacuity)"
        );
    }
}
