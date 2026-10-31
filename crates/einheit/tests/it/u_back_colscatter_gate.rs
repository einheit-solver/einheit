//! **/column-scatter U back-solve — correctness gate.** With
//! [`Options::u_back_colscatter`] on, the dense FTRAN's U leg runs as a column scatter over the
//! **maintained dual store** (`u_col_adj`'s value lane) instead of the shipped row
//! dot-product over `u_rows`. The column-major accumulation reassociates each `out[row]`'s sum
//! (≤1ulp/step vs the dot-product's row-major order), so the lever is a same-optimum path change
//! (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)) — never byte-identity. This gate landed with (the arm was previously
//! test-dark): non-vacuity keys on the guard-only [`SparseLu::colscatter_ftran_count`] counter.
//! The wall verdict lives in the `dual-store-consumer-1155` experiment, never here.

use crate::common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit::lp::basis::{Basis, BasisColumns, SparseLu};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Solution;
use einheit::model::Lp;
use einheit::model::mps::parse_mps;

/// Solve with the colscatter lever on/off (presolve off so the roster models are solved as-is).
fn solve_arm(lp: &Lp, colscatter: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        u_back_colscatter: colscatter,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Same-optimum, fast roster**: the row dot-product carry (the oracle) vs the column-scatter
/// challenger on the maintained store. The reassociation may flip a ratio-test tie; the optimum
/// may not move.
#[test]
fn colscatter_reaches_same_optimum_on_the_fast_roster() {
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Absolute);
    }
}

/// A small dense-column basis for driving the basis-level arms.
struct DenseBasis {
    m: usize,
    a: Vec<f64>,
}
impl DenseBasis {
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[j * self.m + i] = v;
    }
}
impl BasisColumns for DenseBasis {
    fn len(&self) -> usize {
        self.m
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        for r in 0..self.m {
            let v = self.a[i * self.m + r];
            if v != 0.0 {
                f(r, v);
            }
        }
    }
}

/// An upper-bidiagonal-ish basis with genuine U off-diagonals, so the colscatter arm has real
/// column lists to walk (a pure diagonal would make both arms trivially identical).
fn banded_basis(m: usize) -> DenseBasis {
    let mut b = DenseBasis {
        m,
        a: vec![0.0; m * m],
    };
    for i in 0..m {
        b.set(i, i, 2.0);
        if i + 1 < m {
            b.set(i, i + 1, 1.0); // super-diagonal → U off-diagonals after factorization
        }
    }
    b
}

/// **Non-vacuity + maintained-store equivalence (basis level).** Factorize, run an FT-update
/// chain (the maintained value lane is patched through each commit), then dense-FTRAN with the
/// colscatter on: the guard-only counter must fire, and the result must agree with the
/// dot-product arm on the same factorization within the reassociation band (≤1ulp/step scaled).
#[test]
fn colscatter_fires_and_matches_the_dot_product_through_an_ft_chain() {
    let m = 40;
    let mk = || {
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&banded_basis(m)), "banded basis nonsingular");
        // A short FT chain replacing three basis columns with sparse entering columns — the
        // maintained store is patched (or rebuilt on demand) across these commits.
        for (pivot_row, spread) in [(5usize, 3usize), (17, 9), (31, 2)] {
            let entering: Vec<(usize, f64)> =
                vec![(pivot_row, 3.0), ((pivot_row + spread) % m, 0.5)];
            let mut img = vec![0.0; m];
            let mut seed = vec![0.0; m];
            for &(r, v) in &entering {
                seed[r] = v;
            }
            lu.ftran(&seed, &mut img);
            assert!(lu.update(pivot_row, &img, &entering), "FT update accepted");
        }
        lu
    };
    let mut on = mk();
    on.set_u_back_colscatter(true);
    let off = mk();

    let mut seed = vec![0.0; m];
    seed[3] = 1.0;
    seed[m - 2] = -2.0;
    let mut out_on = vec![0.0; m];
    let mut out_off = vec![0.0; m];
    on.ftran(&seed, &mut out_on);
    off.ftran(&seed, &mut out_off);

    assert_lever_fired(
        on.colscatter_ftran_count(),
        off.colscatter_ftran_count(),
        "colscatter U back-solve on the banded FT chain",
    );
    for (i, (&a, &b)) in out_on.iter().zip(&out_off).enumerate() {
        let tol = 1e-12 * a.abs().max(b.abs()).max(1.0);
        assert!(
            (a - b).abs() <= tol,
            "colscatter diverged from the dot-product at row {i}: {a} vs {b}"
        );
    }
}
