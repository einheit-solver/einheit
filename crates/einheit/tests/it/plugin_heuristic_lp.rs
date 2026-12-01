//! **A plugin heuristic's LP solve** — `Ctx::solve_lp`, the LP a heuristic solves through its
//! context.
//!
//! Arms:
//! * with no changes, the solve starts from the root's optimal basis and needs no iteration, where
//!   a cold solve of the same LP needs some (the warm start is real);
//! * a bound change, a side change and a new objective each move the optimum to the value the
//!   changed LP has, and a point from it offered as a proposal becomes the incumbent;
//! * a change naming a column or row out of range is refused;
//! * a heuristic that solves LPs and offers nothing leaves the search's answer and node count as
//!   they are without it (the racer's own LP is not touched).

#![cfg(feature = "mip")]

use std::sync::{Arc, Mutex};

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::plugin::{self, Heuristic};
use einheit::model::ModelBuilder;
use einheit_plugin_sdk::mip::{AtRoot, Ctx, LpChanges, LpOutcome, LpSolve, MipItems};
use einheit_plugin_sdk::{Error, Plugin};

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — the root LP's optimum is (1, 3/4), 4.5; the
/// integer optimum is 3 at (1, 0).
fn knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, 1.0);
    let y = b.add_var("y", 2.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2];
    lp
}

/// A market-split style equality knapsack with a slack: many nodes, deterministic.
fn hard(n: usize) -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Minimize);
    let mut seed: u64 = 12_345;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % 97 + 3
    };
    let weights: Vec<f64> = (0..n).map(|_| next() as f64).collect();
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
        .collect();
    let slack = b.add_var("s", 1000.0, 0.0, f64::INFINITY);
    let target = (weights.iter().sum::<f64>() / 2.0).floor() + 0.5;
    let mut row: Vec<_> = vars.iter().copied().zip(weights).collect();
    row.push((slack, 1.0));
    b.add_constraint("split", &row, target, target);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp.col_type.push(VarType::Continuous);
    lp
}

/// What one run of the probing heuristic saw: each solve, in order.
type Seen = Arc<Mutex<Vec<Result<LpSolve, String>>>>;

/// Solves each of its change sets once, at the root, records the outcome, and offers the optimal
/// point of the solves `offer` names.
struct Probe {
    changes: Vec<LpChanges>,
    offer: Vec<usize>,
    seen: Seen,
}

impl einheit_plugin_sdk::mip::Heuristic for Probe {
    fn run(&self, ctx: &Ctx<'_>, _x: &[f64]) -> Result<(), Error> {
        for (k, changes) in self.changes.iter().enumerate() {
            let solve = ctx.solve_lp(changes);
            if self.offer.contains(&k)
                && let Ok(LpSolve {
                    outcome: LpOutcome::Optimal { x, .. },
                    ..
                }) = &solve
            {
                ctx.offer_point(x)?;
            }
            self.seen
                .lock()
                .unwrap()
                .push(solve.map_err(|e| e.to_string()));
        }
        Ok(())
    }
}

fn probe(changes: Vec<LpChanges>, offer: Vec<usize>, seen: &Seen) -> Heuristic {
    let seen = Arc::clone(seen);
    let mut registry = plugin::registry();
    registry
        .add_plugin(Plugin::new("test", "0.1.0").mip_heuristic(
            "probe",
            AtRoot::Inline,
            0,
            move |_| {
                Ok(Probe {
                    changes: changes.clone(),
                    offer: offer.clone(),
                    seen: Arc::clone(&seen),
                })
            },
        ))
        .unwrap();
    plugin::heuristic(&registry, "probe").unwrap()
}

/// A search whose root reaches the plugin heuristic with the model as written: no presolve, no
/// coefficient strengthening, no cuts, no heuristic of einheit's that could install an incumbent
/// first, one racer.
fn bare(heuristics: Vec<Heuristic>) -> mip::Options {
    mip::Options {
        heuristics,
        presolve: false,
        root_cuts: false,
        fix_propagate: false,
        pumps: vec![],
        feasibility_jump: false,
        feasible_rounding: false,
        dive: false,
        sub_mip: false,
        heuristic_queue: false,
        probing: false,
        // The rows as written: the tests name a row's side and read the LP's optimum on them.
        coefficient_strengthening: false,
        // One racer: the node-count comparison needs one search path.
        workers: Some(1),
        // No restart: a heuristic runs at every root, and the tests count its runs at one root.
        restart: false,
        ..mip::Options::default()
    }
}

fn optimal(solve: &Result<LpSolve, String>) -> (Vec<f64>, f64, u64) {
    match solve {
        Ok(LpSolve {
            outcome: LpOutcome::Optimal { x, objective },
            iters,
        }) => (x.clone(), *objective, *iters),
        other => panic!("expected an optimal solve, got {other:?}"),
    }
}

#[test]
fn an_unchanged_solve_starts_from_the_roots_optimal_basis() {
    let lp = knapsack();
    let seen = Seen::default();
    let sol = mip::solve(
        &lp,
        &bare(vec![probe(vec![LpChanges::default()], vec![], &seen)]),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "the heuristic ran once, at the root");
    let (x, objective, iters) = optimal(&seen[0]);
    assert!((objective - 4.5).abs() < 1e-9);
    assert!((x[0] - 1.0).abs() < 1e-9 && (x[1] - 0.75).abs() < 1e-9);
    assert_eq!(iters, 0, "warm from the root's optimal basis");
    // Non-vacuity: the same LP solved cold takes iterations.
    let cold = einheit::lp::solve(&lp, &einheit::lp::Options::default());
    assert!(cold.iters > 0);
}

#[test]
fn bounds_sides_and_objective_change_the_lp_and_its_point_can_be_offered() {
    let lp = knapsack();
    let seen = Seen::default();
    let changes = vec![
        // y fixed to 0: optimum (1, 0), 3, integral — offered.
        LpChanges {
            bounds: vec![(1, 0.0, 0.0)],
            ..LpChanges::default()
        },
        // cap ≤ 3: optimum (1, 0), 3.
        LpChanges {
            sides: vec![(0, f64::NEG_INFINITY, 3.0)],
            ..LpChanges::default()
        },
        // maximize y alone: optimum 1.
        LpChanges {
            objective: Some(vec![0.0, 1.0]),
            ..LpChanges::default()
        },
    ];
    let sol = mip::solve(&lp, &bare(vec![probe(changes, vec![0], &seen)]));
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 3.0).abs() < 1e-9);
    assert_eq!(
        sol.heur_incumbents, 1,
        "the offered point became the incumbent"
    );
    assert_eq!(sol.contributors, ["test.probe@0.1.0"]);
    let seen = seen.lock().unwrap();
    let objectives: Vec<f64> = seen.iter().map(|s| optimal(s).1).collect();
    for (got, want) in objectives.iter().zip([3.0, 3.0, 1.0]) {
        assert!((got - want).abs() < 1e-9, "objectives {objectives:?}");
    }
    let (x, _, _) = optimal(&seen[1]);
    assert!((x[0] - 1.0).abs() < 1e-9 && x[1].abs() < 1e-9);
}

#[test]
fn a_change_out_of_range_is_refused() {
    let lp = knapsack();
    let seen = Seen::default();
    let changes = vec![
        LpChanges {
            bounds: vec![(2, 0.0, 1.0)],
            ..LpChanges::default()
        },
        LpChanges {
            sides: vec![(1, 0.0, 1.0)],
            ..LpChanges::default()
        },
        LpChanges {
            bounds: vec![(0, 1.0, 0.0)],
            ..LpChanges::default()
        },
        LpChanges {
            objective: Some(vec![1.0]),
            ..LpChanges::default()
        },
    ];
    let _ = mip::solve(&lp, &bare(vec![probe(changes, vec![], &seen)]));
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 4);
    assert!(seen.iter().all(Result::is_err), "{seen:?}");
}

#[test]
fn solving_through_the_context_leaves_the_search_as_it_was() {
    let lp = hard(14);
    let without = mip::solve(&lp, &bare(vec![]));
    let seen = Seen::default();
    let changes = vec![
        LpChanges {
            bounds: vec![(0, 1.0, 1.0), (1, 0.0, 0.0)],
            ..LpChanges::default()
        },
        LpChanges {
            objective: Some(vec![0.0; lp.num_cols()]),
            ..LpChanges::default()
        },
    ];
    let with = mip::solve(&lp, &bare(vec![probe(changes, vec![], &seen)]));
    assert_eq!(seen.lock().unwrap().len(), 2, "the heuristic solved");
    assert!(seen.lock().unwrap().iter().all(Result::is_ok));
    assert_eq!(with.status, without.status);
    assert_eq!(with.nodes, without.nodes);
    assert!((with.objective - without.objective).abs() < 1e-9);
    // Non-vacuity: the search branched, so a disturbed root LP would have shown.
    assert!(without.nodes > 1);
}
