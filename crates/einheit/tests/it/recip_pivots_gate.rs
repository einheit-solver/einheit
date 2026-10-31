//! **Reciprocal pivots — correctness gate.** `SparseLu::set_recip_pivots(true)` (`lp.simplex.solves.recip_pivots`)
//! finalizes every U pivot as `acc * (1/diag)` instead of `acc / diag`, taking the divide's latency
//! off the back-solve's row-to-row dependency chain. Two properties:
//!
//! * **Mechanism pin** — on a diagonal basis `B = 3·I` and right-hand side `7·e_k`, the division
//!   path returns `fl(7/3)` and the reciprocal path returns `fl(7 · fl(1/3))`; the two differ in the
//!   last place, so the test can tell which path ran. Both are within one ulp of `7/3`.
//! * **Same optimum through the FT chain** — the published optimum of greenbea and 25fv47 with the
//!   reciprocal pivots armed (the pivot `1/diag` is refreshed at every refactorize and at both places
//!   an update writes a diagonal; a stale reciprocal would corrupt the solve and the optimum with
//!   it), and with them disarmed.

use einheit::lp::basis::{Basis, BasisColumns, SparseLu};
use einheit::lp::pricing::Devex;
use einheit::lp::simplex::{Options, PresolveMode, solve_with_pricing};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;

use crate::common;
use common::fixture;

/// `m×m` diagonal basis as a [`BasisColumns`] view.
struct DiagBasis(Vec<f64>);

impl BasisColumns for DiagBasis {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        f(i, self.0[i]);
    }
}

#[test]
fn the_reciprocal_path_multiplies_where_the_carry_divides() {
    let m = 5;
    let b = DiagBasis(vec![3.0; m]);
    let mut rhs = vec![0.0; m];
    rhs[2] = 7.0;
    let divided = 7.0_f64 / 3.0;
    let multiplied = 7.0_f64 * (1.0_f64 / 3.0);
    assert_ne!(
        divided.to_bits(),
        multiplied.to_bits(),
        "the pin needs an operand pair where x/d and x*(1/d) round differently"
    );
    for (armed, expected) in [(false, divided), (true, multiplied)] {
        let mut lu = SparseLu::new(m);
        lu.set_recip_pivots(armed);
        assert!(lu.refactorize(&b), "diagonal basis is nonsingular");
        let mut x = vec![0.0; m];
        lu.ftran(&rhs, &mut x);
        assert_eq!(
            x[2].to_bits(),
            expected.to_bits(),
            "ftran, recip_pivots={armed}: got {} expected {expected}",
            x[2]
        );
        let mut y = vec![0.0; m];
        lu.btran(&rhs, &mut y);
        assert_eq!(
            y[2].to_bits(),
            expected.to_bits(),
            "btran, recip_pivots={armed}: got {} expected {expected}",
            y[2]
        );
    }
    // arming after the factorization refreshes the reciprocals from the live factor
    let mut lu = SparseLu::new(m);
    assert!(lu.refactorize(&b));
    lu.set_recip_pivots(true);
    let mut x = vec![0.0; m];
    lu.ftran(&rhs, &mut x);
    assert_eq!(
        x[2].to_bits(),
        multiplied.to_bits(),
        "late arming refreshes inv_diag"
    );
}

/// Published Netlib optima (the same anchors the behaviour-identity goldens use).
const FIXTURES: &[(&str, f64)] = &[
    ("greenbea.mps", -7.255_524_812_984_587e7),
    ("25fv47.mps", 5.501_845_888_3e3),
];

fn solve(name: &str, recip: bool) -> (Status, f64) {
    let lp = parse_mps(&fixture(name)).expect("fixture parses");
    let basis = SparseLu::new(lp.num_rows());
    basis.set_recip_pivots(recip);
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve_with_pricing(&lp, &opts, basis, Devex::new());
    (sol.status, sol.objective)
}

#[test]
fn both_arms_land_the_published_optimum_through_the_ft_chain() {
    for &(name, published) in FIXTURES {
        for recip in [false, true] {
            let (st, obj) = solve(name, recip);
            assert_eq!(st, Status::Optimal, "{name} / recip_pivots={recip}");
            assert!(
                ((obj - published) / published).abs() < 1e-7,
                "{name} / recip_pivots={recip}: {obj} is not the published {published}"
            );
        }
    }
}
