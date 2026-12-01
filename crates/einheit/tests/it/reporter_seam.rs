//! Gate for the Reporter output seam: the hooks fire in order with sane payloads (a
//! counting probe reporter), every mode returns the SAME answer as the plain path (output may
//! never change the solve), and `Silent` stays the untouched default. The zero-cost property
//! itself is structural (`R::ACTIVE = false` makes the hook sites statically dead), so what's
//! testable here is behavioral identity.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::reporter::{HeuristicsQueue, Reporter, SearchEvent};
use einheit::model::ModelBuilder;

/// The default options with Local-MIP off. These tests count the hooks a search fires and compare
/// node counts, and with Local-MIP's point the cutoff probe can prove the knapsack before its
/// root LP ends: a search with no root to report and no node.
fn defaults() -> mip::Options {
    mip::Options {
        local_mip: false,
        ..mip::Options::default()
    }
}

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — fractional root, optimum 3 at (1, 0): small,
/// but it exercises root + branching + an incumbent install.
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

/// Counting probe: records every hook and sanity-checks each payload as it arrives.
#[derive(Default)]
struct Probe {
    roots: u32,
    incumbents: u32,
    progresses: u32,
    /// Progress events before the root event: the root reporting while it runs.
    root_rows: u32,
    dones: u32,
    /// Every incumbent event must carry an incumbent value (it was just installed).
    incumbent_payload_ok: bool,
}

impl Reporter for Probe {
    const ACTIVE: bool = true;

    fn on_root(&mut self, e: &SearchEvent) {
        self.roots += 1;
        assert_eq!(
            e.nodes, 1,
            "root event must arrive after exactly the root solve"
        );
    }

    fn on_incumbent(&mut self, e: &SearchEvent) {
        self.incumbents += 1;
        self.incumbent_payload_ok = e.incumbent.is_some();
    }

    fn on_progress(&mut self, e: &SearchEvent) {
        if self.roots == 0 {
            self.root_rows += 1;
            assert_eq!(e.frontier, 0, "a root row comes before the tree");
        } else {
            self.progresses += 1;
        }
    }

    fn on_done(&mut self, _sol: &einheit::mip::Solution) {
        self.dones += 1;
    }

    fn progress_due(&mut self, _elapsed: f64) -> bool {
        true // fire on every node — the probe wants maximum coverage, not a throttle
    }
}

#[test]
fn hooks_fire_and_answer_is_unchanged() {
    // One racer: the identity is checked on exact node and iteration counts, and the progress
    // count is one per node, both of which hold for a single racer (with several, only the lead
    // reports and the tree varies run to run).
    let lp = knapsack();
    let one = mip::Options {
        workers: Some(1),
        // The dual-simplex root: the tree is compared exactly, and a raced root can take either
        // method's basis.
        root_lp: mip::RootLp::Dual,
        ..defaults()
    };
    let plain = mip::solve(
        &lp,
        &one.clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );

    let mut probe = Probe::default();
    let reported = mip::solve_reported(
        &lp,
        &one.clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
        &mut probe,
    );
    probe.on_done(&reported);

    // Behavioral identity: a reporter observes, never steers.
    assert_eq!(reported.status, mip::Status::Optimal);
    assert_eq!(reported.objective.to_bits(), plain.objective.to_bits());
    assert_eq!(reported.nodes, plain.nodes);
    assert_eq!(reported.lp_iters, plain.lp_iters);

    // The hooks fired: rows while the root ran (at least the root LP's), one root, at least one
    // installed incumbent (the optimum), progress ticks (progress_due always-true ⇒ one per
    // post-root node), one done from the owner.
    assert!(probe.root_rows >= 1, "no progress row while the root ran");
    assert_eq!(probe.roots, 1);
    assert!(probe.incumbents >= 1, "no incumbent event on a solved MIP");
    assert!(
        probe.incumbent_payload_ok,
        "incumbent event without an incumbent value"
    );
    assert_eq!(
        u64::from(probe.progresses),
        reported.nodes - 1,
        "always-due progress must tick once per post-root node"
    );
    assert_eq!(probe.dones, 1);
}

#[test]
fn familiar_and_fancy_do_not_change_the_answer() {
    // The shipped human modes ride the same seam: same proven optimum, node-for-node.
    let lp = knapsack();
    let plain = mip::solve(
        &lp,
        &defaults().with_brancher(mip::BranchingRule::most_fractional()),
    );

    let mut fam = einheit::mip::Familiar::new(&lp, "knapsack");
    let f = mip::solve_reported(
        &lp,
        &defaults().with_brancher(mip::BranchingRule::most_fractional()),
        &mut fam,
    );
    fam.on_done(&f);

    let mut fx = einheit::mip::Fancy::headless();
    let x = mip::solve_reported(
        &lp,
        &defaults().with_brancher(mip::BranchingRule::most_fractional()),
        &mut fx,
    );
    fx.on_done(&x);

    for sol in [f, x] {
        assert_eq!(sol.status, mip::Status::Optimal);
        assert_eq!(sol.objective.to_bits(), plain.objective.to_bits());
        assert_eq!(sol.nodes, plain.nodes);
    }
}

/// Records the racer count the search reports.
#[derive(Default)]
struct Racers(Vec<usize>);

impl Reporter for Racers {
    const ACTIVE: bool = true;

    fn on_racers(&mut self, racers: usize) {
        self.0.push(racers);
    }
}

#[test]
fn the_reporter_is_told_the_racers_that_search() {
    let lp = knapsack();
    for (opts, searching) in [
        // On the racers' idle time every racer searches.
        (
            mip::Options {
                workers: Some(3),
                heuristic_queue: true,
                heuristic_queue_time: mip::HeurTime::Idle,
                ..defaults()
            },
            3,
        ),
        // A heuristics worker of its own takes the last racer's thread: the single slot without
        // the pool, where every thread is a racer.
        (
            mip::Options {
                workers: Some(3),
                heuristic_queue: true,
                heuristic_queue_time: mip::HeurTime::Thread,
                heuristic_queue_capacity: 1,
                heuristic_pool: false,
                ..defaults()
            },
            2,
        ),
    ] {
        let mut told = Racers::default();
        let sol = mip::solve_reported(&lp, &opts, &mut told);
        assert_eq!(sol.racers, searching);
        assert_eq!(sol.racers + usize::from(sol.heur_worker), 3);
        assert_eq!(told.0, vec![searching]);
    }
}

/// Records what found each incumbent and every queue snapshot beside the progress ticks.
#[derive(Default)]
struct Sources {
    found: Vec<Option<&'static str>>,
    queues: Vec<HeuristicsQueue>,
    progresses: usize,
}

impl Reporter for Sources {
    const ACTIVE: bool = true;

    fn on_incumbent_by(&mut self, e: &SearchEvent, by: Option<&'static str>) {
        assert!(
            e.incumbent.is_some(),
            "an incumbent event carries its value"
        );
        self.found.push(by);
    }

    fn on_queue(&mut self, q: HeuristicsQueue) {
        self.queues.push(q);
    }

    fn on_progress(&mut self, _e: &SearchEvent) {
        self.progresses += 1;
    }

    fn progress_due(&mut self, _elapsed: f64) -> bool {
        true
    }
}

#[test]
fn each_incumbent_names_what_found_it_and_each_tick_carries_the_queue() {
    let lp = knapsack();
    for (queue, capacity) in [(false, 1), (true, 4)] {
        let opts = mip::Options {
            workers: Some(2),
            heuristic_queue: queue,
            heuristic_queue_capacity: capacity,
            ..defaults()
        };
        let mut told = Sources::default();
        let sol = mip::solve_reported(&lp, &opts, &mut told);
        assert_eq!(sol.status, mip::Status::Optimal);
        assert!(!told.found.is_empty(), "no incumbent reported");
        for by in &told.found {
            let by = by.expect("an installed incumbent names its source");
            assert!(
                [
                    "leaf",
                    "dive",
                    "fix-propagate",
                    "pump",
                    "rounding",
                    "sub-mip",
                    "closed-rens",
                    "proximity",
                    "crossover",
                    "mutation",
                    "feasibility-jump",
                    "local-mip",
                    "tempering",
                    "offered",
                    "carried",
                ]
                .contains(&by),
                "unknown source {by}"
            );
        }
        // One snapshot before every progress tick, and it describes the queue the search runs.
        assert_eq!(told.queues.len(), told.progresses);
        for q in &told.queues {
            assert_eq!(q.on, queue);
            assert_eq!(q.capacity, capacity);
            assert!(q.queued <= q.capacity);
            assert!(q.jobs_paid <= q.jobs_run);
        }
    }
}

/// A market-split model with a solution of zero slack: `rows` rows over `cols` binaries, each
/// row's right-hand side the sum of its coefficients over a fixed subset, and an objective that
/// sums the rows' slacks. Its optimum, 0, is the objective's floor, so whichever thread finds it
/// halts the search at once, a helper as often as the lead.
fn market_split(rows: usize, cols: usize, seed: u64) -> Model {
    let mut state = seed;
    let mut draw = |n: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    let mut b = ModelBuilder::new();
    let x: Vec<_> = (0..cols)
        .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
        .collect();
    let chosen: Vec<bool> = (0..cols).map(|_| draw(2) == 1).collect();
    for i in 0..rows {
        let coef: Vec<f64> = (0..cols).map(|_| (draw(99) + 1) as f64).collect();
        let rhs: f64 = (0..cols).filter(|&j| chosen[j]).map(|j| coef[j]).sum();
        let over = b.add_var(format!("over{i}"), 1.0, 0.0, f64::INFINITY);
        let under = b.add_var(format!("under{i}"), 1.0, 0.0, f64::INFINITY);
        let mut row: Vec<_> = x.iter().zip(&coef).map(|(&v, &c)| (v, c)).collect();
        row.push((over, -1.0));
        row.push((under, 1.0));
        b.add_constraint(format!("r{i}"), &row, rhs, rhs);
    }
    let mut lp = b.build().unwrap();
    lp.col_type
        .iter_mut()
        .take(cols)
        .for_each(|t| *t = VarType::Binary);
    lp
}

/// The objective of the last incumbent the search reported.
#[derive(Default)]
struct LastIncumbent(Option<f64>);

impl Reporter for LastIncumbent {
    const ACTIVE: bool = true;

    fn on_incumbent_by(&mut self, e: &SearchEvent, _by: Option<&'static str>) {
        self.0 = e.incumbent;
    }
}

#[test]
fn the_incumbent_that_ends_the_search_is_reported() {
    // Several racers, so the zero-slack point is found by a helper in most runs; only the lead
    // reports, and the point halts the search before the lead's loop sees it.
    for seed in 1..=12 {
        let lp = market_split(3, 24, seed);
        let opts = mip::Options {
            workers: Some(8),
            ..defaults()
        };
        let mut told = LastIncumbent::default();
        let sol = mip::solve_reported(&lp, &opts, &mut told);
        assert_eq!(sol.status, mip::Status::Optimal, "seed {seed}");
        // Zero within the solve's tolerances: the slacks are continuous.
        assert!(sol.objective.abs() < 1e-9, "seed {seed}: {}", sol.objective);
        assert_eq!(
            told.0,
            Some(sol.objective),
            "seed {seed}: the reporter last heard of another incumbent"
        );
    }
}
