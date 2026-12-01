//! A root fix-and-propagate walk's final LP takes at most as many simplex iterations as the root
//! LP took from a slack basis.
//!
//! The model below has a root LP one pivot from a slack basis, while the walk along its point
//! ends with a final LP that must lift twenty continuous columns, a pivot each. The search's walk
//! stops that LP at the root's own count and ends `lp-unfinished`; the search still proves the
//! optimum.

#![cfg(feature = "mip")]

use einheit::lp::{Model, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

const LIFTS: usize = 20;

/// min −10y + 100z + Σ x_j  s.t.  2y − z ≤ 1,  x_j + y ≥ ½ (j < 20), y, z binary, x_j ≥ 0.
/// The root LP sits at y = ½, z = 0, every x_j = 0. The walk along it fixes z = 0 (its value is
/// integral), propagation fixes y = 0, and the final LP must lift every x_j to ½. The optimum is
/// 10: y = z = 0, every x_j = ½.
fn lifts() -> Model {
    let mut b = ModelBuilder::new();
    let y = b.add_var("y", -10.0, 0.0, 1.0);
    let z = b.add_var("z", 100.0, 0.0, 1.0);
    b.add_constraint("r", &[(y, 2.0), (z, -1.0)], f64::NEG_INFINITY, 1.0);
    for j in 0..LIFTS {
        let x = b.add_var(format!("x{j}"), 1.0, 0.0, f64::INFINITY);
        b.add_constraint(
            format!("lift{j}"),
            &[(x, 1.0), (y, 1.0)],
            0.5,
            f64::INFINITY,
        );
    }
    let mut lp = b.build().unwrap();
    lp.col_type = [vec![VarType::Binary; 2], vec![VarType::Continuous; LIFTS]].concat();
    lp
}

#[test]
fn the_walks_final_lp_stops_at_the_root_lps_own_iterations() {
    let opts = mip::Options {
        // One racer, no presolve and no cut loop: the walk reads the root LP of this model as
        // given. Most-fractional branching: strong branching's child LPs would install an
        // incumbent before the walk, which then does not run.
        workers: Some(1),
        presolve: false,
        root_cuts: false,
        fix_propagate: true,
        // The dual simplex alone at the root: the walk's LP bound is the root LP's simplex
        // iterations, and when the interior-point method wins the root race (ADR 0199, the root
        // LP races the dual simplex against the interior-point method) there are none, so the
        // premise below would not hold.
        root_lp: mip::RootLp::Dual,
        // Coefficient strengthening off: it rewrites the row over y and z, and the premise below
        // is the pivot count of the root LP of the model as given.
        coefficient_strengthening: false,
        ..mip::Options::default()
    }
    .with_brancher(mip::BranchingRule::most_fractional());
    let sol = mip::solve(&lifts(), &opts);
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 10.0).abs() < 1e-6, "{}", sol.objective);
    assert!(
        sol.root_lp_iters < LIFTS as u64,
        "the fixture's premise: the root LP takes fewer pivots than the walk's LP needs ({})",
        sol.root_lp_iters
    );
    assert_eq!(
        sol.fixprop_stop, "lp-unfinished",
        "the walk along the LP point stopped its final LP at the root's {} iterations",
        sol.root_lp_iters
    );
}
