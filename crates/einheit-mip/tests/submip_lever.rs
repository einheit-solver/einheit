//! The root sub-MIP (`MipOptions::sub_mip`): RINS improves an incumbent the root heuristics
//! found, RENS finds one when they found none, both through the same verification as every
//! candidate, and neither changes the optimum.
//!
//! The model is ten cover pairs `x_i + z_i ≥ 1` (cost 1 and 2), whose LP is integral, and a
//! triangle `y_a + y_b ≥ 1` over three pairs (cost 1 each), whose LP sits at `y = ½`. The optimum
//! is 12. A plugin heuristic proposes the point with every `y` at 1, objective 13: it agrees with
//! the root LP on all twenty pair columns and disagrees on the triangle, which is the
//! neighbourhood RINS then searches. Without it, RENS fixes the twenty integral LP values and
//! boxes the triangle to `{0, 1}`.

use einheit_lp::{Lp, LpBuilder, VarType};
use einheit_mip::plugin::PrimalHeuristic;
use einheit_mip::{MipOptions, MipStatus, solve_mip};
use std::sync::Arc;

const PAIRS: usize = 10;

fn model() -> Lp {
    let mut b = LpBuilder::new();
    let x: Vec<_> = (0..PAIRS)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, 1.0))
        .collect();
    let z: Vec<_> = (0..PAIRS)
        .map(|i| b.add_var(format!("z{i}"), 2.0, 0.0, 1.0))
        .collect();
    let y: Vec<_> = (0..3)
        .map(|i| b.add_var(format!("y{i}"), 1.0, 0.0, 1.0))
        .collect();
    for i in 0..PAIRS {
        b.add_constraint(
            format!("p{i}"),
            &[(x[i], 1.0), (z[i], 1.0)],
            1.0,
            f64::INFINITY,
        );
    }
    for (a, c) in [(0, 1), (1, 2), (0, 2)] {
        b.add_constraint(
            format!("t{a}{c}"),
            &[(y[a], 1.0), (y[c], 1.0)],
            1.0,
            f64::INFINITY,
        );
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2 * PAIRS + 3];
    lp
}

/// Every pair at its cheap column, every triangle column at 1: feasible, objective 13.
struct Poor;

impl PrimalHeuristic for Poor {
    fn name(&self) -> &str {
        "poor"
    }

    fn run(&self, lp: &Lp, _root_x: &[f64], _remaining: Option<f64>) -> Option<Vec<f64>> {
        let mut x = vec![0.0; lp.num_cols()];
        x[..PAIRS].fill(1.0);
        x[2 * PAIRS..].fill(1.0);
        Some(x)
    }
}

fn opts(sub_mip: bool, node_limit: Option<u64>) -> MipOptions {
    MipOptions {
        racers: 1,
        node_limit,
        sub_mip,
        // Fix-and-propagate would find the optimum on its own; the test needs the poor point (or no
        // point) to be what the sub-MIP starts from.
        fix_propagate: false,
        // Root cuts off for the same reason: the loop closes this model's root at its optimum.
        root_cuts: false,
        heuristics: vec![Arc::new(Poor)],
        ..MipOptions::default()
    }
}

/// At a one-node limit nothing but the root runs: off, the incumbent is the heuristic's 13; on,
/// RINS over the triangle finds 12, and its stats say so.
#[test]
fn rins_improves_the_root_incumbent() {
    let lp = model();
    let off = solve_mip(&lp, &opts(false, Some(1)));
    assert!(
        (off.objective - 13.0).abs() < 1e-9,
        "off: {}",
        off.objective
    );
    assert_eq!(off.sub_mip_stop, "not-run");

    let on = solve_mip(&lp, &opts(true, Some(1)));
    assert!((on.objective - 12.0).abs() < 1e-9, "on: {}", on.objective);
    assert_eq!((on.sub_mip_kind, on.sub_mip_stop), ("rins", "found"));
    let share = 2.0 * PAIRS as f64 / (2 * PAIRS + 3) as f64;
    assert!(
        (on.sub_mip_fixed_share - share).abs() < 1e-12,
        "{}",
        on.sub_mip_fixed_share
    );
    assert!(on.sub_mip_nodes >= 1);
}

/// With no root incumbent, RENS over the rounded triangle finds the optimum at the root, where
/// the one-node search alone ends with no point at all.
#[test]
fn rens_finds_a_first_incumbent() {
    let lp = model();
    let none = |sub_mip| MipOptions {
        heuristics: Vec::new(),
        ..opts(sub_mip, Some(1))
    };
    let off = solve_mip(&lp, &none(false));
    assert!(!off.objective.is_finite(), "off found {}", off.objective);
    let on = solve_mip(&lp, &none(true));
    assert!((on.objective - 12.0).abs() < 1e-9, "on: {}", on.objective);
    assert_eq!((on.sub_mip_kind, on.sub_mip_stop), ("rens", "found"));
}

/// Run to the end, the optimum is the same with and without it.
#[test]
fn the_sub_mip_never_changes_the_optimum() {
    let lp = model();
    for racers in [1, 3] {
        let off = solve_mip(
            &lp,
            &MipOptions {
                racers,
                ..opts(false, None)
            },
        );
        let on = solve_mip(
            &lp,
            &MipOptions {
                racers,
                ..opts(true, None)
            },
        );
        assert_eq!(off.status, MipStatus::Optimal);
        assert_eq!(on.status, MipStatus::Optimal);
        assert!((off.objective - 12.0).abs() < 1e-9 && (on.objective - 12.0).abs() < 1e-9);
    }
}
