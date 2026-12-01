//! **The MIP plugin gate** — observers and controllers on a branch-and-bound search, and the
//! brancher and heuristic extension points.
//!
//! Arms:
//! * an observer sees the root, every incumbent and the end, on the event thread, and the search
//!   returns the same answer and node count as without it;
//! * a controller that stops at its first snapshot ends the search with `Stopped` and its name,
//!   having solved fewer nodes than the full search (non-vacuity: the instance runs long enough to
//!   be snapshotted);
//! * a brancher looked up by name runs the same search as the type it names;
//! * a heuristic's feasible proposal becomes the incumbent, an infeasible one is refused;
//! * a `Reporter` wrapped as an observer receives the same events.

#![cfg(feature = "mip")]

use std::sync::{Arc, Mutex};

use einheit::lp::{Control, Controller, Model, Observer, Progress, SearchEvent, Sense, VarType};
use einheit::mip;
use einheit::mip::plugin::{self, Heuristic};
use einheit::mip::{Reporter, ReporterObserver};
use einheit::model::ModelBuilder;
use einheit_plugin_sdk::mip::{AtRoot, Ctx, MipItems};
use einheit_plugin_sdk::{Error, Plugin};

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — optimum 3 at (1, 0).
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

/// The default options with Local-MIP off. These tests watch the root event and compare node
/// counts, and with Local-MIP's point the cutoff probe can prove a tiny model before its root LP
/// ends: a search with no root to report and no node.
fn defaults() -> mip::Options {
    mip::Options {
        local_mip: false,
        ..mip::Options::default()
    }
}

/// max x + y  s.t.  x + y ≤ 1,  x, y binary — the root LP's optimum is already integral.
fn integral_root() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, 1.0);
    let y = b.add_var("y", 1.0, 0.0, 1.0);
    b.add_constraint("one", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2];
    lp
}

/// A market-split style equality knapsack: many nodes, no early incumbent. Deterministic.
fn hard(n: usize) -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Minimize);
    let mut vars = Vec::new();
    let mut seed: u64 = 12_345;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % 97 + 3
    };
    let weights: Vec<f64> = (0..n).map(|_| next() as f64).collect();
    for (j, _) in weights.iter().enumerate() {
        vars.push(b.add_var(format!("x{j}"), 1.0, 0.0, 1.0));
    }
    let row: Vec<_> = vars.iter().zip(&weights).map(|(&v, &w)| (v, w)).collect();
    let half = (weights.iter().sum::<f64>() / 2.0).floor() + 0.5;
    b.add_constraint("split", &row, half, half + 0.25);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

#[derive(Default)]
struct Journal(Mutex<Vec<String>>);

impl Observer for Journal {
    fn on_root(&self, _: &SearchEvent) {
        self.0.lock().unwrap().push("root".into());
    }
    fn on_incumbent(&self, e: &SearchEvent) {
        assert!(e.incumbent.is_some());
        self.0.lock().unwrap().push("incumbent".into());
    }
    fn on_nodes(&self, _: &SearchEvent) {
        self.0.lock().unwrap().push("nodes".into());
    }
    fn on_search_end(&self, _: &SearchEvent) {
        self.0.lock().unwrap().push("end".into());
    }
}

/// The root event comes first even when the root LP's point is integral and becomes the
/// incumbent at once: the hook order is root, then incumbents, then the end.
#[test]
fn an_integral_root_reports_the_root_before_its_incumbent() {
    let journal = Arc::new(Journal::default());
    // Presolve and root cuts off: the root LP itself must be the integral point, with nothing
    // solved before it.
    let mut opts = mip::Options {
        workers: Some(1),
        presolve: false,
        root_cuts: false,
        ..defaults()
    };
    opts.callbacks.add_observer(journal.clone());
    let got = mip::solve(
        &integral_root(),
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(got.status, mip::Status::Optimal);
    assert_eq!(got.nodes, 1);
    let events = journal.0.lock().unwrap().clone();
    assert_eq!(events, ["root", "incumbent", "end"], "{events:?}");
}

#[test]
fn an_observer_sees_the_search_and_changes_nothing() {
    let lp = knapsack();
    let plain = mip::solve(
        &lp,
        &defaults().with_brancher(mip::BranchingRule::most_fractional()),
    );
    let journal = Arc::new(Journal::default());
    let mut opts = defaults();
    opts.callbacks.add_observer(journal.clone());
    let watched = mip::solve(
        &lp,
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(watched.status, mip::Status::Optimal);
    assert_eq!(
        (watched.nodes, watched.objective),
        (plain.nodes, plain.objective)
    );
    let events = journal.0.lock().unwrap().clone();
    assert_eq!(
        events.first().map(String::as_str),
        Some("root"),
        "{events:?}"
    );
    assert_eq!(events.last().map(String::as_str), Some("end"), "{events:?}");
    assert!(events.iter().any(|e| e == "incumbent"), "{events:?}");
}

struct StopAtFirstSnapshot;

impl Controller for StopAtFirstSnapshot {
    fn name(&self) -> &str {
        "first-snapshot"
    }
    fn poll(&self, _: &Progress) -> Control {
        Control::Continue
    }
    fn poll_search(&self, _: &SearchEvent) -> Control {
        Control::Stop
    }
}

#[test]
fn a_controller_stops_the_search_and_is_named() {
    let lp = hard(40);
    let budget = mip::Options {
        time_limit: Some(3.0),
        ..defaults()
    };
    let full = mip::solve(
        &lp,
        &budget
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert!(
        full.wall_secs > 0.3,
        "the instance must outlast a snapshot: {}s",
        full.wall_secs
    );
    let mut opts = budget.clone();
    opts.callbacks = einheit::lp::Callbacks::new().control(StopAtFirstSnapshot);
    let stopped = mip::solve(
        &lp,
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(stopped.status, mip::Status::Stopped);
    assert_eq!(stopped.status.as_str(), "stopped");
    assert_eq!(stopped.stopped_by.as_deref(), Some("first-snapshot"));
    assert!(
        stopped.nodes < full.nodes,
        "{} vs {}",
        stopped.nodes,
        full.nodes
    );
}

#[test]
fn a_brancher_by_name_is_the_rule_it_names() {
    let lp = knapsack();
    let registry = plugin::registry();
    let by_name = mip::solve(
        &lp,
        &defaults().with_brancher(plugin::brancher(&registry, "most-fractional").unwrap()),
    );
    let by_type = mip::solve(
        &lp,
        &defaults().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(
        (by_name.nodes, by_name.objective),
        (by_type.nodes, by_type.objective)
    );
    assert!(plugin::brancher(&registry, "pseudocost").is_ok());
    assert!(plugin::brancher(&registry, "nope").is_err());
}

/// Offers one fixed point while there is no incumbent.
struct Propose(Vec<f64>);

impl einheit_plugin_sdk::mip::Heuristic for Propose {
    fn run(&self, ctx: &Ctx<'_>, _x: &[f64]) -> Result<(), Error> {
        if ctx.incumbent().is_none() {
            ctx.offer_point(&self.0)?;
        }
        Ok(())
    }
}

/// The heuristic `test.propose`, offering `x`, from a plugin built here.
fn propose(x: Vec<f64>) -> Heuristic {
    let mut registry = plugin::registry();
    registry
        .add_plugin(Plugin::new("test", "0.1.0").mip_heuristic(
            "propose",
            AtRoot::Inline,
            0,
            move |_| Ok(Propose(x.clone())),
        ))
        .unwrap();
    plugin::heuristic(&registry, "propose").unwrap()
}

#[test]
fn a_heuristic_proposal_is_verified_before_it_counts() {
    let lp = knapsack();
    // (0, 1) is feasible with objective 2; the optimum 3 still wins the search.
    // Fix-and-propagate off: it runs before plugin heuristics and would install the incumbent
    // first, and this test counts what the plugin's proposal does.
    // Root cuts off: the loop closes the knapsack's root, before plugin heuristics run.
    // The heuristics queue off: on it a sub-MIP runs from the racers' node points and can install
    // the optimum as a heuristic incumbent too, and this test counts the plugin's proposals alone.
    // Coefficient strengthening off: it rewrites the knapsack's row to `x + y ≤ 1` and the root
    // LP lands on the optimum, which closes the search before plugin heuristics run.
    let opts = mip::Options {
        heuristics: vec![propose(vec![0.0, 1.0])],
        fix_propagate: false,
        // The pump off, as below: only the plugin's proposal may count.
        pumps: vec![],
        root_cuts: false,
        heuristic_queue: false,
        coefficient_strengthening: false,
        ..defaults()
    };
    let sol = mip::solve(
        &lp,
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert_eq!(sol.heur_incumbents, 1);
    assert!((sol.objective - 3.0).abs() < 1e-9);
    // The point that became the incumbent names its plugin.
    assert_eq!(sol.contributors, ["test.propose@0.1.0"]);

    // (1, 1) violates the capacity row: refused.
    let opts = mip::Options {
        heuristics: vec![propose(vec![1.0, 1.0])],
        fix_propagate: false,
        // The pump off: it would crack the knapsack, and only the plugin's proposal may count.
        pumps: vec![],
        // The queue off, as above: only the plugin's proposal may count.
        heuristic_queue: false,
        // The model as written, as above.
        coefficient_strengthening: false,
        ..defaults()
    };
    let sol = mip::solve(
        &lp,
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.heur_incumbents, 0);
    assert!((sol.objective - 3.0).abs() < 1e-9);
}

#[derive(Default)]
struct Counting {
    roots: u32,
    incumbents: u32,
}

impl Reporter for Counting {
    const ACTIVE: bool = true;
    fn on_root(&mut self, _: &SearchEvent) {
        self.roots += 1;
    }
    fn on_incumbent(&mut self, _: &SearchEvent) {
        self.incumbents += 1;
    }
}

#[test]
fn a_reporter_runs_as_an_observer() {
    let lp = knapsack();
    let reporter = Arc::new(ReporterObserver::new(Counting::default()));
    let mut opts = defaults();
    opts.callbacks.add_observer(reporter.clone());
    let sol = mip::solve(
        &lp,
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    drop(opts);
    let counting = Arc::try_unwrap(reporter).ok().unwrap().into_inner();
    assert_eq!(counting.roots, 1);
    assert!(counting.incumbents >= 1);
}

/// Counts its calls and offers nothing.
struct Count(Arc<std::sync::atomic::AtomicUsize>);

impl einheit_plugin_sdk::mip::Heuristic for Count {
    fn run(&self, _ctx: &Ctx<'_>, _x: &[f64]) -> Result<(), Error> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}

/// A plugin heuristic run at every node is an arm of the heuristics' time budget: with the budget
/// off it runs at every node, and with a share too small for a second call it runs once, as a
/// built-in heuristic beside the tree does.
#[test]
fn a_plugin_heuristic_at_nodes_is_held_to_the_time_budget() {
    // max Σ (j + 3)·x_j  s.t.  Σ (j + 5)·x_j ≤ 40,  15 binaries: a tree of many nodes.
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x: Vec<_> = (0..15u32)
        .map(|j| b.add_var(format!("x{j}"), f64::from(j + 3), 0.0, 1.0))
        .collect();
    let row: Vec<_> = (0..15u32)
        .map(|j| (x[j as usize], f64::from(j + 5)))
        .collect();
    b.add_constraint("cap", &row, f64::NEG_INFINITY, 40.5);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 15];
    let calls = |budget: f64| {
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = Arc::clone(&count);
        let mut registry = plugin::registry();
        registry
            .add_plugin(Plugin::new("test", "0.1.0").mip_heuristic(
                "count",
                AtRoot::Never,
                1,
                move |_| Ok(Count(Arc::clone(&seen))),
            ))
            .unwrap();
        // One racer, no cuts and no heuristics of its own, so the tree has nodes to call it at.
        let sol = mip::solve(
            &lp,
            &mip::Options {
                workers: Some(1),
                heuristics: vec![plugin::heuristic(&registry, "count").unwrap()],
                heuristic_budget_share: budget,
                root_cuts: false,
                heuristic_queue: false,
                fix_propagate: false,
                pumps: vec![],
                ..mip::Options::default()
            },
        );
        assert_eq!(sol.status, mip::Status::Optimal);
        (count.load(std::sync::atomic::Ordering::Relaxed), sol.nodes)
    };
    let (off, nodes) = calls(0.0);
    assert!(
        nodes > 10 && off as u64 >= nodes / 2,
        "{off} calls over {nodes} nodes"
    );
    let (budgeted, _) = calls(1e-12);
    assert_eq!(budgeted, 1, "a share too small for a second call");
}
