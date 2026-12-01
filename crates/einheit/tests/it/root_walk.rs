//! Root fix-and-propagate walks from the root LP's own point, before the root cut loop
//! (`fix_propagate_before_cuts`).
//!
//! Arms:
//! * a walk before the loop whose point prunes the root ends the search there, and the loop never
//!   runs; on the same model the loop runs and adds cuts without the walk, and with the walk after
//!   it (non-vacuity: the loop has work here, and the placement is what skips it);
//! * the walk's point reaches observers after the root event: the hook order stays root, then
//!   incumbents, then the end;
//! * a walk before the loop that finds no point walks again from the cut loop's point after it,
//!   as the walk does with the option off.

#![cfg(feature = "mip")]

use std::sync::{Arc, Mutex};

use einheit::lp::{Model, Observer, SearchEvent, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// max x + y  s.t.  2x + 2y ≤ 3,  x, y binary. The root LP's optimum has x + y = 1.5 with one
/// column at 1. The walk fixes that column first (its value is integral), propagation fixes the
/// other at 0, and the point, objective 1, prunes the root: the objective moves in whole units,
/// so no point beats 1 below the root bound 1.5.
fn half_knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, 1.0);
    let y = b.add_var("y", 1.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 2.0), (y, 2.0)], f64::NEG_INFINITY, 3.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2];
    lp
}

fn opts(fix_propagate: bool, fix_propagate_before_cuts: bool) -> mip::Options {
    mip::Options {
        // One racer and no presolve: the root LP solves this model as given, the same way every
        // run.
        workers: Some(1),
        presolve: false,
        // Symmetry handling off: x and y are interchangeable, and its fixing closes the root LP
        // at the optimum, which leaves the walk and the cut loop nothing to do.
        symmetry: false,
        // Coefficient strengthening off for the same reason: it rewrites the row to `x + y ≤ 1`.
        coefficient_strengthening: false,
        // Every arm names the cut loop and the walk's placement: the others must show the loop
        // running.
        root_cuts: true,
        fix_propagate,
        fix_propagate_before_cuts,
        // The pump off: on by default, it would supply a root point beside the walk's.
        pumps: vec![],
        ..mip::Options::default()
    }
}

#[test]
fn a_walk_point_that_prunes_the_root_leaves_the_cut_loop_unrun() {
    let lp = half_knapsack();
    for (name, arm) in [
        ("without the walk", opts(false, true)),
        ("with the walk after the loop", opts(true, false)),
    ] {
        let sol = mip::solve(&lp, &arm);
        assert_eq!(sol.status, mip::Status::Optimal, "{name}");
        assert_eq!(sol.objective, 1.0, "{name}");
        assert!(
            sol.root_cut_rounds >= 1,
            "{name}: the loop must have work on this model: {} rounds, stop {}",
            sol.root_cut_rounds,
            sol.root_cut_stop
        );
    }

    let with = mip::solve(&lp, &opts(true, true));
    assert_eq!(with.status, mip::Status::Optimal);
    assert_eq!(with.objective, 1.0);
    assert_eq!(with.fixprop_found, 1, "the walk's point is the incumbent");
    assert_eq!(
        (with.root_cut_rounds, with.root_cut_stop),
        (0, "off"),
        "the walk ran before the loop, and its point left nothing to cut"
    );
    assert_eq!(with.nodes, 1, "the root alone");
}

#[derive(Default)]
struct Journal(Mutex<Vec<&'static str>>);

impl Observer for Journal {
    fn on_root(&self, _: &SearchEvent) {
        self.0.lock().unwrap().push("root");
    }
    fn on_incumbent(&self, e: &SearchEvent) {
        assert!(e.incumbent.is_some());
        self.0.lock().unwrap().push("incumbent");
    }
    fn on_search_end(&self, _: &SearchEvent) {
        self.0.lock().unwrap().push("end");
    }
}

#[test]
fn the_walks_point_reaches_observers_after_the_root() {
    let journal = Arc::new(Journal::default());
    let mut o = opts(true, true);
    o.callbacks.add_observer(journal.clone());
    let got = mip::solve(&half_knapsack(), &o);
    assert_eq!(got.status, mip::Status::Optimal);
    assert_eq!(got.fixprop_found, 1, "the walk found the incumbent");
    let events = journal.0.lock().unwrap().clone();
    assert_eq!(events, ["root", "incumbent", "end"], "{events:?}");
}

/// max 5x + y + z  s.t.  2x + 9y + 8z = 9,  x, y, z integer in [0, 2]. The only integer point is
/// y = 1 (objective 1); the root LP's point is fractional, and both walks, along the LP's point and
/// along the locks, end without a point.
fn walks_find_nothing() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 2.0);
    let y = b.add_var("y", 1.0, 0.0, 2.0);
    let z = b.add_var("z", 1.0, 0.0, 2.0);
    b.add_constraint("eq", &[(x, 2.0), (y, 9.0), (z, 8.0)], 9.0, 9.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 3];
    lp
}

#[test]
fn a_walk_before_the_loop_that_finds_nothing_walks_again_after_it() {
    let lp = walks_find_nothing();
    let arm = |before| mip::Options {
        // No cuts: the cut loop's point is the root LP's, so the walk after the loop repeats the
        // walk before it, step for step. No cutoff probing: its probes prove the first incumbent
        // at the root, and the test needs the root branched. No parity check: the equation makes
        // y odd, which fixes y = 1 and leaves no walk to run. No restart: the root's reduced-cost
        // fixing would restart on a model whose root closes, and the test needs the root branched.
        // No probing rounds and probing's own side budget: both reshape the model, and the
        // walks must find nothing on it.
        implied_strengthening: mip::ImpliedStrengthening::Off,
        probing_budget: mip::probing::ProbeBudget::default(),
        root_cuts: false,
        restart: false,
        probing_cutoff: false,
        parity: false,
        ..opts(true, before)
    };
    let after = mip::solve(&lp, &arm(false));
    assert_eq!(after.status, mip::Status::Optimal);
    assert_eq!(after.objective, 1.0);
    assert_eq!(
        after.fixprop_found, 0,
        "the walks find no point on this model"
    );
    assert!(after.fixprop_walks >= 1, "the walk after the loop ran");
    assert!(after.nodes > 1, "the root is branched");

    let both = mip::solve(&lp, &arm(true));
    assert_eq!(both.status, mip::Status::Optimal);
    assert_eq!(both.objective, 1.0);
    assert_eq!(both.fixprop_found, 0);
    assert_eq!(
        both.fixprop_walks,
        2 * after.fixprop_walks,
        "the walk before the loop found nothing, so the walk after it ran too"
    );
}
