//! The root sub-MIP (`mip::Options::sub_mip`): RINS improves an incumbent the root heuristics
//! found, RENS finds one when they found none, both through the same verification as every
//! candidate, and neither changes the optimum.
//!
//! The model is ten cover pairs `x_i + z_i ≥ 1` (cost 1 and 2), whose LP is integral, and a
//! triangle `y_a + y_b ≥ 1` over three pairs (cost 1 each), whose LP sits at `y = ½`. The optimum
//! is 12. A plugin heuristic proposes the point with every `y` at 1, objective 13: it agrees with
//! the root LP on all twenty pair columns and disagrees on the triangle, which is the
//! neighbourhood RINS then searches. Without it, RENS fixes the twenty integral LP values and
//! boxes the triangle to `{0, 1}`.

#![cfg(feature = "mip")]

use einheit::lp::{Model, VarType};
use einheit::mip;
use einheit::mip::plugin::{self, Heuristic};
use einheit::model::ModelBuilder;
use einheit_plugin_sdk::mip::{AtRoot, Ctx, MipItems};
use einheit_plugin_sdk::{Error, Plugin};

const PAIRS: usize = 10;

fn model() -> Model {
    let mut b = ModelBuilder::new();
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

impl einheit_plugin_sdk::mip::Heuristic for Poor {
    fn run(&self, ctx: &Ctx<'_>, _root_x: &[f64]) -> Result<(), Error> {
        if ctx.incumbent().is_some() {
            return Ok(());
        }
        let mut x = vec![0.0; ctx.lp().n_cols];
        x[..PAIRS].fill(1.0);
        x[2 * PAIRS..].fill(1.0);
        ctx.offer_point(&x)
    }
}

/// [`Poor`] as a heuristic from a plugin built here.
fn poor() -> Heuristic {
    let mut registry = plugin::registry();
    registry
        .add_plugin(
            Plugin::new("test", "0.1.0").mip_heuristic("poor", AtRoot::Inline, 0, |_| Ok(Poor)),
        )
        .unwrap();
    plugin::heuristic(&registry, "poor").unwrap()
}

fn opts(sub_mip: bool, node_limit: Option<u64>) -> mip::Options {
    mip::Options {
        workers: Some(1),
        node_limit,
        sub_mip,
        // No heuristics queue on the lone racer: its jobs run a sub-MIP whatever `sub_mip` says,
        // and the tests compare the root's inline sub-MIP on and off.
        heuristic_queue_one_racer: false,
        // Fix-and-propagate would find the optimum on its own; the test needs the poor point (or no
        // point) to be what the sub-MIP starts from.
        fix_propagate: false,
        // The pump off too: on by default, it would supply a root point.
        pumps: vec![],
        // Root cuts off for the same reason: the loop closes this model's root at its optimum.
        root_cuts: false,
        // The pairwise rule fixes every z_i, which x_i dominates, and [`Poor`] writes its point
        // into the model's own column layout.
        presolve_dominated_pairs: false,
        // The closed-root phase off: with no point from the heuristics it would find one before
        // the sub-MIP these tests measure.
        closed_root: false,
        // No probing rounds: they reshape the triangle, and the root incumbent must be the
        // heuristic's 13 for RINS to improve on it.
        implied_strengthening: mip::ImpliedStrengthening::Off,
        heuristics: vec![poor()],
        ..mip::Options::default()
    }
}

/// At a one-node limit nothing but the root runs: off, the incumbent is the heuristic's 13; on,
/// RINS over the triangle finds 12, and its stats say so.
#[test]
fn rins_improves_the_root_incumbent() {
    let lp = model();
    let off = mip::solve(
        &lp,
        &opts(false, Some(1)).with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert!(
        (off.objective - 13.0).abs() < 1e-9,
        "off: {}",
        off.objective
    );
    assert_eq!(off.sub_mip_stop, "not-run");

    let on = mip::solve(
        &lp,
        &opts(true, Some(1)).with_brancher(mip::BranchingRule::most_fractional()),
    );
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
    let none = |sub_mip| mip::Options {
        heuristics: Vec::new(),
        ..opts(sub_mip, Some(1))
    };
    let off = mip::solve(
        &lp,
        &none(false).with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert!(!off.objective.is_finite(), "off found {}", off.objective);
    let on = mip::solve(
        &lp,
        &none(true).with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert!((on.objective - 12.0).abs() < 1e-9, "on: {}", on.objective);
    assert_eq!((on.sub_mip_kind, on.sub_mip_stop), ("rens", "found"));
}

/// Run to the end, the optimum is the same with and without it.
#[test]
fn the_sub_mip_never_changes_the_optimum() {
    let lp = model();
    for racers in [1, 3] {
        let off = mip::solve(
            &lp,
            &mip::Options {
                workers: Some(racers),
                ..opts(false, None)
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        let on = mip::solve(
            &lp,
            &mip::Options {
                workers: Some(racers),
                ..opts(true, None)
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(off.status, mip::Status::Optimal);
        assert_eq!(on.status, mip::Status::Optimal);
        assert!((off.objective - 12.0).abs() < 1e-9 && (on.objective - 12.0).abs() < 1e-9);
    }
}
