//! Gate for the Reporter output seam: the hooks fire in order with sane payloads (a
//! counting probe reporter), every mode returns the SAME answer as the plain path (output may
//! never change the solve), and `Silent` stays the untouched default. The zero-cost property
//! itself is structural (`R::ACTIVE = false` makes the hook sites statically dead), so what's
//! testable here is behavioral identity.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::reporter::{Reporter, SearchEvent};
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
        racers: 1,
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

    let mut fx = einheit::mip::Fancy::new();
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
                racers: 3,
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
                racers: 3,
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
