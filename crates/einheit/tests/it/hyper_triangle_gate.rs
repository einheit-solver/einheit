//! **Per-triangle routing — correctness gate.** `SparseLu::set_hyper_triangle(Some(f))`
//! (`lp.simplex.solves.hyper.triangle = F | "off"`) routes every input-sparse solve's first triangle sparse and decides
//! the second on the first leg's count: the base-frame dense sweep past `f·m`, the reachability
//! pass otherwise. Two properties, on the two Netlib fixtures that ship with the crate:
//!
//! * **Same optimum, any fraction** — the switch only chooses which of two arithmetically
//!   equivalent second legs runs; `Some(0.05)`, `Some(0.5)` and the carry must all land the
//!   published optimum.
//! * **Non-vacuity** — the armed arms report `hyper_triangle_dense_legs > 0` at `0.05` (a second
//!   leg went dense), the carry exactly `0`.

use einheit::lp::basis::SparseLu;
use einheit::lp::pricing::Devex;
use einheit::lp::simplex::{Options, PresolveMode, solve_with_pricing};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;

use crate::common;
use common::fixture;

const FIXTURES: &[(&str, f64)] = &[
    ("greenbea.mps", -7.255_524_812_984_587e7),
    ("25fv47.mps", 5.501_845_888_3e3),
];

fn solve(name: &str, frac: Option<f64>) -> (Status, f64, u64) {
    let lp = parse_mps(&fixture(name)).expect("fixture parses");
    let basis = SparseLu::new(lp.num_rows());
    basis.set_hyper_triangle(frac);
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve_with_pricing(&lp, &opts, basis, Devex::new());
    (sol.status, sol.objective, sol.hyper_triangle_dense_legs)
}

#[test]
fn every_fraction_lands_the_published_optimum_and_only_the_armed_arms_route_a_leg_dense() {
    for &(name, published) in FIXTURES {
        let (st_off, obj_off, legs_off) = solve(name, None);
        let (st_lo, obj_lo, legs_lo) = solve(name, Some(0.05));
        let (st_hi, obj_hi, _) = solve(name, Some(0.5));
        for (arm, st, obj) in [
            ("carry", st_off, obj_off),
            ("0.05", st_lo, obj_lo),
            ("0.5", st_hi, obj_hi),
        ] {
            assert_eq!(st, Status::Optimal, "{name} / {arm}");
            assert!(
                ((obj - published) / published).abs() < 1e-7,
                "{name} / {arm}: {obj} is not the published {published}"
            );
        }
        assert_eq!(legs_off, 0, "{name}: the carry routes no second leg dense");
        assert!(
            legs_lo > 0,
            "{name}: at 0.05 some second leg must go dense (non-vacuity)"
        );
    }
}
