//! Root restarts' correctness gate ([`einheit::mip::restart`], [`mip::Options::restart`]):
//!
//! 1. **The search proves the enumerated optimum with restarts on.** On small random pure-integer
//!    models, with the restart share set so that any root fixing restarts, at one racer and at
//!    three, with presolve on and off. A restart that drops the incumbent, or reads a restarted
//!    search that finds nothing better as infeasible, fails here: the restarted model holds no
//!    point at least as good as the incumbent, so only the carried incumbent answers it.
//! 2. **The incumbent is carried over.** A knapsack search handed its optimum at the root
//!    restarts, and the restarted model, which holds no better point, answers with that optimum.
//!    A restart that drops the incumbent reports such a model infeasible.
//! 3. **The mechanism runs.** On knapsacks the root fixing restarts the search, and the answer is
//!    the one the search without restarts proves.
//! 4. **The two shares are apart.** The racing probe restarts at its own share
//!    ([`mip::Options::probing_restart_min_fixed_share`]); the root restart's share does not move it.
//! 5. **The rules for when it fires, and the carried incumbent, change no answer.** The search
//!    proves the enumerated optimum under every rule ([`mip::Options::restart_late`],
//!    [`mip::Options::restart_min_reduction`]) with the restarted search centring its
//!    neighbourhoods on the incumbent it carries ([`mip::Options::restart_reference`]); a
//!    chain that must remove every free column ends after one restart; and the carried
//!    incumbent reaches the restarted search, whose root sub-MIPs are centred on it.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::HeurTime;
use einheit::mip::plugin::{self, Heuristic};
use einheit::model::ModelBuilder;
use einheit_plugin_sdk::mip::{AtRoot, Ctx, MipItems};
use einheit_plugin_sdk::{Error, Plugin};

/// Tiny deterministic LCG — the models are reproducible bit for bit.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

/// A coefficient: mostly small dyadic values, sometimes thirds or tenths (not exact in binary).
fn coef(rng: &mut Lcg) -> f64 {
    let sign = if rng.int(0, 1) == 0 { -1.0 } else { 1.0 };
    sign * match rng.int(0, 9) {
        0..=6 => rng.int(1, 16) as f64 / 4.0,
        7 => rng.int(1, 9) as f64 / 3.0,
        8 => rng.int(1, 30) as f64 / 10.0,
        _ => rng.int(1, 5) as f64,
    }
}

/// A small pure-integer model: `n` columns with boxes inside `[-2, 3]`, `m` rows whose sides sit
/// near the activity of a random point of the box, and a random objective, maximized or
/// minimized.
fn integer_mip(rng: &mut Lcg, n: usize, m: usize) -> Model {
    let mut b = ModelBuilder::new();
    b.sense(if rng.int(0, 1) == 0 {
        Sense::Maximize
    } else {
        Sense::Minimize
    });
    let lo: Vec<i64> = (0..n).map(|_| rng.int(-2, 0)).collect();
    let hi: Vec<i64> = (0..n).map(|j| lo[j] + rng.int(1, 3)).collect();
    let vars: Vec<_> = (0..n)
        .map(|j| {
            let c = rng.int(-5, 9) as f64;
            b.add_var(format!("x{j}"), c, lo[j] as f64, hi[j] as f64)
        })
        .collect();
    for i in 0..m {
        let mut row = Vec::new();
        for (j, &v) in vars.iter().enumerate() {
            if rng.int(0, 2) != 0 {
                row.push((j, v, coef(rng)));
            }
        }
        if row.is_empty() {
            row.push((0, vars[0], 1.0));
        }
        let at: f64 = row
            .iter()
            .map(|&(j, _, a)| a * rng.int(lo[j], hi[j]) as f64)
            .sum();
        let shift = rng.int(-2, 2) as f64 / 2.0;
        let r: Vec<_> = row.iter().map(|&(_, v, a)| (v, a)).collect();
        let (l, u) = match rng.int(0, 3) {
            0 => (f64::NEG_INFINITY, at + shift),
            1 => (at + shift, f64::INFINITY),
            2 => (at, at),
            _ => (at + shift - 1.0, at + shift + 1.0),
        };
        b.add_constraint(format!("r{i}"), &r, l, u);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; n];
    lp
}

fn dir(lp: &Model) -> f64 {
    if lp.sense == Sense::Maximize {
        -1.0
    } else {
        1.0
    }
}

/// Whether integer point `x` satisfies every row of `lp` (to 1e-9, so a non-dyadic coefficient's
/// rounding does not decide it).
fn feasible(lp: &Model, x: &[i64]) -> bool {
    let mut act = vec![0.0; lp.num_rows()];
    for (j, &v) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * v as f64;
        }
    }
    act.iter().enumerate().all(|(i, &a)| {
        let s = 1e-9 * a.abs().max(1.0);
        a >= lp.row_lower[i] - s && a <= lp.row_upper[i] + s
    })
}

/// Every integer point of the box `lo`/`hi` that satisfies `lp`'s rows.
fn feasible_points(lp: &Model, lo: &[f64], hi: &[f64]) -> Vec<Vec<i64>> {
    let n = lp.num_cols();
    let lo: Vec<i64> = lo.iter().map(|&v| v as i64).collect();
    let hi: Vec<i64> = hi.iter().map(|&v| v as i64).collect();
    if lo.iter().zip(&hi).any(|(l, h)| l > h) {
        return Vec::new();
    }
    let mut x = lo.clone();
    let mut out = Vec::new();
    loop {
        if feasible(lp, &x) {
            out.push(x.clone());
        }
        let mut j = 0;
        loop {
            if j == n {
                return out;
            }
            if x[j] < hi[j] {
                x[j] += 1;
                break;
            }
            x[j] = lo[j];
            j += 1;
        }
    }
}

/// The objective key (minimization sense) of integer point `x`.
fn key(lp: &Model, x: &[i64]) -> f64 {
    dir(lp)
        * lp.obj
            .iter()
            .zip(x)
            .map(|(c, &v)| c * v as f64)
            .sum::<f64>()
}

/// A random node box inside `lp`'s: each column kept, fixed, or narrowed.
/// A 0-1 knapsack, maximized: `n` items with weights in `[10, 60]` and values within 30% of a
/// common value-to-weight ratio, capacity half the total weight — an LP optimum that takes the
/// best ratios and stops at one fractional item, and a tree that branches on the items near the
/// ratio.
fn knapsack(rng: &mut Lcg, n: usize) -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let w: Vec<i64> = (0..n).map(|_| rng.int(10, 60)).collect();
    let vars: Vec<_> = (0..n)
        .map(|j| {
            let v = (w[j] * rng.int(70, 130) / 100) as f64;
            b.add_var(format!("x{j}"), v, 0.0, 1.0)
        })
        .collect();
    let cap = w.iter().sum::<i64>() / 2;
    let row: Vec<_> = vars.iter().zip(&w).map(|(&v, &a)| (v, a as f64)).collect();
    b.add_constraint("cap", &row, f64::NEG_INFINITY, cap as f64);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

fn enumerated_optimum(lp: &Model) -> Option<f64> {
    feasible_points(lp, &lp.col_lower, &lp.col_upper)
        .iter()
        .map(|p| key(lp, p))
        .fold(None, |best, v| Some(best.map_or(v, |b: f64| b.min(v))))
        .map(|k| dir(lp) * k)
}

fn run(lp: &Model, racers: usize, presolve: bool, restart: bool) -> mip::Solution {
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(racers),
            presolve,
            restart,
            // Any root fixing restarts, and so does any fixing of the probe that races the root:
            // the gate reaches the restart path on every model it can.
            restart_min_fixed_share: 1e-9,
            probing_restart_min_fixed_share: 1e-9,
            // Far above any model here: a restart that loses a point makes the search run away,
            // and this turns that into a failed status instead of a hung test.
            node_limit: Some(50_000),
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap()),
    )
}

/// Arm 1: the search with restarts on proves the enumerated optimum (or infeasibility) on 200
/// random pure-integer models, at one racer and at three, with presolve on and off.
#[test]
fn the_search_with_restarts_proves_the_enumerated_optimum() {
    let mut rng = Lcg(2760);
    let mut restarts = 0u64;
    for model in 0..200 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for (racers, presolve) in [(1, true), (1, false), (3, true), (3, false)] {
            let got = run(&lp, racers, presolve, true);
            let what = format!("model {model}, {racers} racers, presolve {presolve}");
            match want {
                None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                Some(z) => {
                    assert_eq!(got.status, mip::Status::Optimal, "{what}");
                    assert!(
                        (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                        "{what}: {} against the enumerated {z}",
                        got.objective
                    );
                }
            }
            restarts += u64::from(got.restarts);
        }
    }
    // Whether a model this small restarts depends on the race's timing at three racers, so the
    // count is reported, not asserted: the knapsack tests below pin, at one racer, that the
    // restart path runs.
    eprintln!("{restarts} restarts");
}

/// Arm 5: the search proves the enumerated optimum (or infeasibility) under every rule for when
/// the restart fires, with the restarted search carrying its incumbent as a reference, at one
/// racer and at three: on 150 random pure-integer models, and on twenty 18-item knapsacks, which
/// restart under every rule.
#[test]
fn the_search_proves_the_enumerated_optimum_under_every_restart_rule() {
    let rules = [
        (mip::RestartLate::Always, 0.0),
        (mip::RestartLate::Flat, 0.1),
        (mip::RestartLate::Never, 0.0),
    ];
    let mut rng = Lcg(3610);
    let mut models = Vec::new();
    for _ in 0..150 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        models.push((integer_mip(&mut rng, n, m), false));
    }
    // Eighteen items: 262,144 points to enumerate.
    for _ in 0..20 {
        models.push((knapsack(&mut rng, 18), true));
    }
    let mut raced = 0u64;
    let mut pinned = [0u64; 3];
    for (model, (lp, is_knapsack)) in models.iter().enumerate() {
        let want = enumerated_optimum(lp);
        for (rule, &(late, min_reduction)) in rules.iter().enumerate() {
            for racers in [1, 3] {
                let got = mip::solve(
                    lp,
                    &mip::Options {
                        workers: Some(racers),
                        restart: true,
                        // Any root fixing restarts.
                        restart_min_fixed_share: 1e-9,
                        restart_late: late,
                        restart_min_reduction: min_reduction,
                        restart_reference: true,
                        node_limit: Some(50_000),
                        ..mip::Options::default()
                    }
                    .with_brancher(
                        mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                    ),
                );
                let what = format!("model {model}, {late:?}, {racers} racers");
                match want {
                    None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                    Some(z) => {
                        assert_eq!(got.status, mip::Status::Optimal, "{what}");
                        assert!(
                            (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                            "{what}: {} against the enumerated {z}",
                            got.objective
                        );
                    }
                }
                if *is_knapsack && racers == 1 {
                    pinned[rule] += u64::from(got.restarts);
                } else {
                    raced += u64::from(got.restarts);
                }
            }
        }
    }
    eprintln!("restarts {pinned:?} on the knapsacks at one racer, {raced} elsewhere");
    // Whether a model of a few columns restarts depends on the race's timing, as in arm 1, so
    // those restarts are counted and not asserted. The knapsacks pin that the restart path ran
    // under every rule: with one racer no race decides whether a knapsack restarts, and it
    // restarts at a root, whose decision is due under every rule, no tree having an age yet.
    for (rule, (late, _)) in rules.iter().enumerate() {
        assert!(
            pinned[rule] > 0,
            "no knapsack restarted at one racer under {late:?}"
        );
    }
}

/// The search without restarts, at one racer.
fn run_base(lp: &Model) -> mip::Solution {
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(1),
            node_limit: Some(50_000),
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap()),
    )
}

/// Arm 5: a restart that removes less than the share asked for is the last on root fixings. On
/// twenty 40-item knapsacks with any root fixing restarting, a chain that must remove every free
/// column never restarts twice where the plain chain does, and every answer is the search's
/// without restarts.
#[test]
fn a_chain_of_restarts_ends_on_a_small_one() {
    let mut rng = Lcg(91);
    let mut chained = 0u32;
    for model in 0..20 {
        let lp = knapsack(&mut rng, 40);
        let run = |min_reduction: f64| {
            mip::solve(
                &lp,
                &mip::Options {
                    // One racer: the comparison does not depend on a race's timing.
                    workers: Some(1),
                    restart: true,
                    restart_min_fixed_share: 1e-9,
                    restart_min_reduction: min_reduction,
                    restart_reference: true,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                }
                .with_brancher(
                    mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                ),
            )
        };
        let off = run_base(&lp);
        let plain = run(0.0);
        let once = run(1.0);
        for (what, sol) in [("plain", &plain), ("once", &once)] {
            assert_eq!(sol.status, mip::Status::Optimal, "model {model}, {what}");
            assert!(
                (sol.objective - off.objective).abs() <= 1e-6 * off.objective.abs().max(1.0),
                "model {model}, {what}: {} with restarts, {} without",
                sol.objective,
                off.objective
            );
        }
        assert!(
            once.restarts <= 1,
            "model {model}: {} restarts though none removed every free column",
            once.restarts
        );
        chained = chained.max(plain.restarts);
    }
    eprintln!("longest chain {chained}");
    assert!(chained >= 2, "no plain chain restarted twice");
}

/// Arm 5: the incumbent reaches the restarted search as a point of its model. On twenty 40-item
/// knapsacks with a sub-MIP at every root and any root fixing restarting, restarted searches
/// centre root sub-MIPs on the incumbent they carry; with the reference off none does; and
/// every answer is the search's without restarts.
#[test]
fn a_restarted_search_is_handed_its_incumbent_as_a_point() {
    let mut rng = Lcg(91);
    let mut carried = 0u64;
    for model in 0..20 {
        let lp = knapsack(&mut rng, 40);
        let run = |reference: bool| {
            mip::solve(
                &lp,
                &mip::Options {
                    // One racer: no race's timing, and the sub-MIP runs at the root itself.
                    workers: Some(1),
                    sub_mip: true,
                    restart: true,
                    restart_min_fixed_share: 1e-9,
                    restart_reference: reference,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                }
                .with_brancher(
                    mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                ),
            )
        };
        let off = run_base(&lp);
        let (with, without) = (run(true), run(false));
        for (what, sol) in [("with", &with), ("without", &without)] {
            assert_eq!(sol.status, mip::Status::Optimal, "model {model}, {what}");
            assert!(
                (sol.objective - off.objective).abs() <= 1e-6 * off.objective.abs().max(1.0),
                "model {model}, {what} the reference: {} against {}",
                sol.objective,
                off.objective
            );
        }
        assert_eq!(
            without.sub_mip_carried, 0,
            "model {model}: a carried centre with the reference off"
        );
        carried += with.sub_mip_carried;
    }
    eprintln!("{carried} root sub-MIPs centred on a carried incumbent");
    assert!(
        carried > 0,
        "no restarted search centred a sub-MIP on its incumbent"
    );
}

/// Probing that races the root ([`mip::Options::probing_race`]) proves the enumerated optimum (or
/// infeasibility) on 200 random pure-integer models, at three racers (a racer probes beside the
/// root) and at one (probing before the search), with presolve on and off. The bounds it finds
/// restart the search or reach every node as global bounds, and neither may change an answer.
#[test]
fn the_search_with_probing_racing_the_root_proves_the_enumerated_optimum() {
    let mut rng = Lcg(4096);
    for model in 0..200 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for (racers, presolve) in [(3, true), (3, false), (1, true)] {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(racers),
                    presolve,
                    probing_race: true,
                    // Any probe that fixes a column restarts: the restart path runs wherever
                    // probing finishes in time.
                    probing_restart_min_fixed_share: 1e-9,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                }
                .with_brancher(
                    mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                ),
            );
            let what = format!("model {model}, {racers} racers, presolve {presolve}");
            match want {
                None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                Some(z) => {
                    assert_eq!(got.status, mip::Status::Optimal, "{what}");
                    assert!(
                        (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                        "{what}: {} against the enumerated {z}",
                        got.objective
                    );
                }
            }
        }
    }
}

/// The heuristics worker pool may not change an answer: with racers moving between the tree and
/// a job queue they join at a single waiting job, 60 random pure-integer models prove the
/// enumerated optimum (or infeasibility), and the pool was used.
#[test]
fn the_worker_pool_proves_the_enumerated_optimum() {
    let mut rng = Lcg(3496);
    let mut joins = 0u64;
    for model in 0..60 {
        let n = rng.int(4, 8) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        let got = mip::solve(
            &lp,
            &mip::Options {
                workers: Some(4),
                heuristic_queue: true,
                heuristic_queue_capacity: 8,
                heuristic_pool: true,
                // Check at every node and jump at any queue length, so the pool is used on models
                // this small.
                heuristic_pool_poll_secs: 0.0,
                // Two jumpers (off by default) so the jumping path is exercised too.
                jumpers: einheit::mip::Share::Count(2),
                heuristic_pool_jump_high: 0.0,
                node_limit: Some(50_000),
                ..mip::Options::default()
            },
        );
        match want {
            None => assert_eq!(got.status, mip::Status::Infeasible, "model {model}"),
            Some(z) => {
                assert_eq!(got.status, mip::Status::Optimal, "model {model}");
                assert!(
                    (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                    "model {model}: {} against the enumerated {z}",
                    got.objective
                );
            }
        }
        joins += got.heur_pool_joins;
    }
    assert!(joins > 0, "no racer joined the pool");
}

/// One racer running the heuristics worker's jobs itself ([`mip::Options::heuristic_queue_one_racer`])
/// proves the enumerated optimum (or infeasibility) on 200 random pure-integer models, with
/// presolve and restarts on and off and with the queue's capacity at one and above: its
/// sub-MIPs and crossover may not change an answer.
#[test]
fn one_racer_running_the_workers_heuristics_proves_the_enumerated_optimum() {
    let mut rng = Lcg(2811);
    let mut jobs = 0u64;
    for model in 0..200 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        // The queue's capacity changes nothing for one racer: it has no queue, and runs every
        // heuristic itself between its nodes.
        let cases = [
            (true, false, 1),
            (true, true, 1),
            (false, true, 1),
            (true, false, 8),
        ];
        for (presolve, restart, capacity) in cases {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(1),
                    presolve,
                    restart,
                    heuristic_queue: true,
                    heuristic_queue_one_racer: true,
                    heuristic_queue_capacity: capacity,
                    restart_min_fixed_share: 1e-9,
                    probing_restart_min_fixed_share: 1e-9,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                },
            );
            let what = format!(
                "model {model}, presolve {presolve}, restart {restart}, capacity {capacity}"
            );
            match want {
                None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                Some(z) => {
                    assert_eq!(got.status, mip::Status::Optimal, "{what}");
                    assert!(
                        (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                        "{what}: {} against the enumerated {z}",
                        got.objective
                    );
                }
            }
            jobs += got.heur_jobs;
        }
    }
    // Non-vacuity: the racer ran the worker's jobs itself; without `heuristic_queue_one_racer` it runs none.
    assert!(jobs > 0, "no job ran");
    let lp = integer_mip(&mut Lcg(2811), 6, 4);
    let off = mip::solve(
        &lp,
        &mip::Options {
            workers: Some(1),
            heuristic_queue: true,
            heuristic_queue_one_racer: false,
            ..mip::Options::default()
        },
    );
    assert_eq!(off.heur_jobs, 0);
}

/// The heuristics queue ([`mip::Options::heuristic_queue`]) proves the enumerated optimum (or
/// infeasibility) on 200 random pure-integer models, with two racers and four, with presolve and
/// restarts on and off, on a worker's thread (with two racers, one searches and one works the
/// queue) and on the racers' idle time ([`HeurTime::Idle`]): deferring the root heuristics and
/// running the sub-MIP from promoted nodes may not change an answer, and a restart decided in
/// the tree keeps it.
#[test]
fn the_search_with_the_heuristics_queue_proves_the_enumerated_optimum() {
    for time in [HeurTime::Thread, HeurTime::Idle] {
        the_queue_proves_the_enumerated_optimum(time);
    }
}

fn the_queue_proves_the_enumerated_optimum(time: HeurTime) {
    let mut rng = Lcg(2810);
    let mut jobs = 0u64;
    for model in 0..200 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for (racers, presolve, restart) in [(2, true, false), (4, true, true), (4, false, true)] {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(racers),
                    presolve,
                    restart,
                    heuristic_queue: true,
                    heuristic_queue_time: time,
                    restart_min_fixed_share: 1e-9,
                    probing_restart_min_fixed_share: 1e-9,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                }
                .with_brancher(
                    mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                ),
            );
            let what = format!(
                "{time:?}: model {model}, {racers} racers, presolve {presolve}, restart {restart}"
            );
            match want {
                None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                Some(z) => {
                    assert_eq!(got.status, mip::Status::Optimal, "{what}");
                    assert!(
                        (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                        "{what}: {} against the enumerated {z}",
                        got.objective
                    );
                }
            }
            jobs += got.heur_jobs;
        }
    }
    eprintln!("{time:?}: {jobs} heuristic jobs");
    assert!(jobs > 0, "{time:?}: no point of the queue was run");
}

/// A knapsack's optimum by dynamic programming over the integer capacity: its value and a point.
fn knapsack_optimum(lp: &Model) -> (f64, Vec<f64>) {
    let n = lp.num_cols();
    let cap = lp.row_upper[0] as usize;
    let w: Vec<usize> = (0..n).map(|j| lp.val[lp.col_ptr[j]] as usize).collect();
    let v: Vec<f64> = lp.obj.clone();
    // best[j][c]: the best value of items 0..j within capacity c.
    let mut best = vec![vec![0.0f64; cap + 1]; n + 1];
    for j in 0..n {
        for c in 0..=cap {
            let skip = best[j][c];
            let take = if w[j] <= c {
                best[j][c - w[j]] + v[j]
            } else {
                f64::NEG_INFINITY
            };
            best[j + 1][c] = skip.max(take);
        }
    }
    let mut x = vec![0.0; n];
    let mut c = cap;
    for j in (0..n).rev() {
        if best[j + 1][c] != best[j][c] {
            x[j] = 1.0;
            c -= w[j];
        }
    }
    (best[n][cap], x)
}

/// Proposes one fixed point at the root, while there is no incumbent.
struct Propose(Vec<f64>);

impl einheit_plugin_sdk::mip::Heuristic for Propose {
    fn run(&self, ctx: &Ctx<'_>, _x: &[f64]) -> Result<(), Error> {
        if ctx.incumbent().is_none() {
            ctx.offer_point(&self.0)?;
        }
        Ok(())
    }
}

/// The heuristic offering `x`, from a plugin built here.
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

/// Arm 2: on twenty 30-item knapsacks whose optimum is handed to the search at the root, the
/// root fixing restarts, the restarted model holds no better point, and the search answers with
/// the optimum it carried over.
#[test]
fn a_restart_from_the_optimum_answers_with_the_optimum() {
    let mut rng = Lcg(2025);
    let mut restarted = 0;
    for model in 0..20 {
        let lp = knapsack(&mut rng, 30);
        let (z, x) = knapsack_optimum(&lp);
        let sol = mip::solve(
            &lp,
            &mip::Options {
                // One racer, the original model's space for the proposal, and the root's point
                // left fractional: no presolve, no root cuts, no fix-and-propagate, so the
                // proposal is the incumbent and the root bound stays above it.
                workers: Some(1),
                presolve: false,
                root_cuts: false,
                fix_propagate: false,
                // The pump off too: on by default, it would supply a root point.
                pumps: vec![],
                heuristics: vec![propose(x)],
                restart: true,
                restart_min_fixed_share: 1e-9,
                probing_restart_min_fixed_share: 1e-9,
                ..mip::Options::default()
            }
            .with_brancher(
                mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
            ),
        );
        assert_eq!(sol.status, mip::Status::Optimal, "model {model}");
        assert!(
            (sol.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
            "model {model}: {} against the optimum {z}",
            sol.objective
        );
        if sol.restarts > 0 {
            restarted += 1;
        }
    }
    assert!(
        restarted >= 10,
        "only {restarted} of 20 knapsacks restarted"
    );
}

/// Arm 3: on twenty 40-item knapsacks the root fixing restarts the search, and every answer is
/// the one the search without restarts proves.
#[test]
fn knapsacks_restart_and_keep_their_optimum() {
    let mut rng = Lcg(91);
    let mut restarted = 0;
    for model in 0..20 {
        let lp = knapsack(&mut rng, 40);
        // One racer: the comparison does not depend on a race's timing.
        let off = run(&lp, 1, true, false);
        let on = run(&lp, 1, true, true);
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        assert_eq!(on.status, mip::Status::Optimal, "model {model}");
        assert!(
            (on.objective - off.objective).abs() <= 1e-6 * off.objective.abs().max(1.0),
            "model {model}: {} with restarts, {} without",
            on.objective,
            off.objective
        );
        // Without a restart the last root is the root.
        assert_eq!(off.last_root.cut_bound, off.root_cut_bound, "model {model}");
        if on.restarts > 0 {
            restarted += 1;
            assert!(
                on.restart_fixed > 0,
                "model {model}: a restart fixed nothing"
            );
            // The last root is the restarted search's: a restriction of the first root's
            // relaxation (maximized), so its bound lies between the optimum and the first root's.
            let last = on.last_root.cut_bound;
            if last.is_finite() {
                let tol = 1e-6 * on.objective.abs().max(1.0);
                assert!(last <= on.root_cut_bound + tol, "model {model}: {last}");
                assert!(last >= on.objective - tol, "model {model}: {last}");
            }
        }
    }
    assert!(restarted > 0, "no knapsack restarted");
}

/// A knapsack ([`knapsack`]) with three binaries beside it, `z + u <= 1`, `z + v <= 1` and
/// `u + v >= 1`: no row fixes `z` from the bounds, and probing `z = 1` proves it zero.
fn knapsack_with_a_probe_fixing(rng: &mut Lcg, n: usize) -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let w: Vec<i64> = (0..n).map(|_| rng.int(10, 60)).collect();
    let vars: Vec<_> = (0..n)
        .map(|j| {
            let v = (w[j] * rng.int(70, 130) / 100) as f64;
            b.add_var(format!("x{j}"), v, 0.0, 1.0)
        })
        .collect();
    let cap = w.iter().sum::<i64>() / 2;
    let row: Vec<_> = vars.iter().zip(&w).map(|(&v, &a)| (v, a as f64)).collect();
    b.add_constraint("cap", &row, f64::NEG_INFINITY, cap as f64);
    let z = b.add_var("z", 0.0, 0.0, 1.0);
    let u = b.add_var("u", 0.0, 0.0, 1.0);
    let v = b.add_var("v", 0.0, 0.0, 1.0);
    b.add_constraint("zu", &[(z, 1.0), (u, 1.0)], f64::NEG_INFINITY, 1.0);
    b.add_constraint("zv", &[(z, 1.0), (v, 1.0)], f64::NEG_INFINITY, 1.0);
    b.add_constraint("uv", &[(u, 1.0), (v, 1.0)], 1.0, f64::INFINITY);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n + 3];
    lp
}

/// Arm 4: the racing probe restarts at its own share. On twenty 40-item knapsacks with one
/// binary beside them that probing fixes, one fixing of 43 binaries is under the probe's default
/// share, so no search restarts, however small the root restart's share is; with the probe's
/// share at any fixing, searches restart, and every answer is the same.
#[test]
fn the_racing_probe_restarts_at_its_own_share() {
    let mut rng = Lcg(77);
    let mut restarted = 0;
    for model in 0..20 {
        let lp = knapsack_with_a_probe_fixing(&mut rng, 40);
        let run = |probe_share: f64| {
            mip::solve(
                &lp,
                &mip::Options {
                    // A racer probes beside the root.
                    workers: Some(3),
                    // The model as given: presolve's own probing would fix `z` first.
                    presolve: false,
                    // A conflict the root's clique table lacks restarts the search whatever the
                    // probe fixes.
                    clique_cuts: false,
                    closed_root: false,
                    // The root restart is off, and its share is not the probe's.
                    restart: false,
                    restart_min_fixed_share: 1e-9,
                    probing_restart_min_fixed_share: probe_share,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                },
            )
        };
        let unmoved = run(mip::Options::default().probing_restart_min_fixed_share);
        let forced = run(1e-9);
        assert_eq!(unmoved.status, mip::Status::Optimal, "model {model}");
        assert_eq!(forced.status, mip::Status::Optimal, "model {model}");
        assert_eq!(
            unmoved.restarts, 0,
            "model {model}: the root restart's share moved the probe's restart"
        );
        assert!(
            (forced.objective - unmoved.objective).abs() <= 1e-6 * unmoved.objective.abs().max(1.0),
            "model {model}: {} restarted, {} not",
            forced.objective,
            unmoved.objective
        );
        if forced.restarts > 0 {
            restarted += 1;
        }
    }
    eprintln!("{restarted} of 20 searches restarted on the probe's fixing");
    assert!(restarted > 0, "no search restarted on the probe's fixing");
}

/// Local-MIP on the heuristics worker offers points through the same verify gate, so the
/// search still proves the enumerated optimum. The worker's first search starts from the bounds
/// nearest zero before any incumbent exists, so it runs on these models;
/// [`local_mip_runs_while_the_worker_idles`] shows it finds points on a model that lasts.
#[test]
fn the_search_with_local_mip_proves_the_enumerated_optimum() {
    let mut rng = Lcg(3165);
    let mut runs = 0;
    for model in 0..200 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for racers in [2, 4] {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(racers),
                    heuristic_queue: true,
                    heuristic_queue_time: HeurTime::Thread,
                    local_mip: true,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                },
            );
            let what = format!("model {model}, {racers} racers");
            runs += got.local_mip_runs;
            match want {
                None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                Some(z) => {
                    assert_eq!(got.status, mip::Status::Optimal, "{what}");
                    assert!(
                        (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                        "{what}: {} against the enumerated {z}",
                        got.objective
                    );
                }
            }
        }
    }
    assert!(runs > 0, "Local-MIP never ran");
}

/// On a market-split model, whose search cannot finish within its second, Local-MIP runs from
/// the incumbent and every point it offers passed the verify gate: the answer is feasible. Four
/// rows `Σ a·x + s⁺ − s⁻ = b` over 40 binaries, `b` half each row's sum, minimizing the slacks:
/// a point exists at once (every `x` at 0), and proving the optimum takes far longer than a second
/// (Cornuéjols & Dawande 1999). The worker searches from each new incumbent before its next queued
/// point; it used to wait for an empty queue, which the tree's posts rarely leave, and a knapsack
/// that solved in 0.3 s made the test fail most runs.
#[test]
fn local_mip_runs_while_the_worker_idles() {
    let mut rng = Lcg(31_650);
    let n = 40;
    let mut b = ModelBuilder::new();
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
        .collect();
    for r in 0..4 {
        let row: Vec<_> = vars.iter().map(|&v| (v, rng.int(0, 99) as f64)).collect();
        let half = (row.iter().map(|&(_, a)| a).sum::<f64>() / 2.0).floor();
        let up = b.add_var(format!("up{r}"), 1.0, 0.0, f64::INFINITY);
        let down = b.add_var(format!("down{r}"), 1.0, 0.0, f64::INFINITY);
        let mut terms = row;
        terms.push((up, 1.0));
        terms.push((down, -1.0));
        b.add_constraint(format!("split{r}"), &terms, half, half);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = (0..n + 8)
        .map(|j| {
            if j < n {
                VarType::Binary
            } else {
                VarType::Continuous
            }
        })
        .collect();
    let got = mip::solve(
        &lp,
        &mip::Options {
            workers: Some(2),
            heuristic_queue: true,
            heuristic_queue_time: HeurTime::Thread,
            local_mip: true,
            time_limit: Some(1.0),
            ..mip::Options::default()
        },
    );
    assert!(got.objective.is_finite(), "{:?}", got.status);
    assert!(
        got.local_mip_runs > 0,
        "Local-MIP never ran: jobs {} heur incumbents {} fj {:?} nodes {} status {:?}",
        got.heur_jobs,
        got.heur_incumbents,
        got.fj_stop,
        got.nodes,
        got.status
    );
    assert!(
        got.local_mip_points > 0,
        "Local-MIP found no point in {} searches",
        got.local_mip_runs
    );
}

/// The queue sorted by value takes a node job only when it is likely enough to find
/// ([`mip::Options::heuristic_queue_post_min_value`]): with the floor at a chance no node job reaches, the
/// racers post none and the searches run far fewer heuristic jobs than with no floor, and both
/// prove the same optimum.
#[test]
fn the_value_floor_keeps_unlikely_node_jobs_out_of_the_queue() {
    let mut rng = Lcg(3560);
    let (mut floored, mut open) = (0u64, 0u64);
    for model in 0..40 {
        let n = rng.int(14, 20) as usize;
        let m = rng.int(6, 10) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let solve = |floor: f64| {
            mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(2),
                    heuristic_queue: true,
                    heuristic_queue_capacity: 64,
                    heuristic_queue_post_min_value: floor,
                    node_limit: Some(200_000),
                    ..mip::Options::default()
                },
            )
        };
        let (without, with) = (solve(0.0), solve(0.999_999));
        assert_eq!(without.status, with.status, "model {model}");
        if without.status == mip::Status::Optimal {
            assert!(
                (without.objective - with.objective).abs()
                    <= 1e-6 * without.objective.abs().max(1.0),
                "model {model}: {} with the floor against {} without",
                with.objective,
                without.objective
            );
        }
        open += without.heur_jobs;
        floored += with.heur_jobs;
    }
    eprintln!("heuristic jobs: {open} without a floor, {floored} with it");
    assert!(open > 0, "no node job was run without a floor");
    assert!(
        2 * floored < open,
        "the floor kept node jobs: {floored} against {open} without it"
    );
}

/// Probing again after a restart ([`mip::Options::restart_probe_again`]) may not change an
/// answer: with any probe fixing restarting the search, and each restarted search racing the
/// probes again, 200 random pure-integer models prove the enumerated optimum (or infeasibility)
/// at three racers, with presolve on and off.
#[test]
fn probing_again_after_a_restart_proves_the_enumerated_optimum() {
    let mut rng = Lcg(7919);
    for model in 0..200 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for presolve in [true, false] {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(3),
                    presolve,
                    probing_race: true,
                    restart_probe_again: true,
                    restart_min_fixed_share: 1e-9,
                    probing_restart_min_fixed_share: 1e-9,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                }
                .with_brancher(
                    mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                ),
            );
            let what = format!("model {model}, presolve {presolve}");
            match want {
                None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                Some(z) => {
                    assert_eq!(got.status, mip::Status::Optimal, "{what}");
                    assert!(
                        (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                        "{what}: {} against the enumerated {z}",
                        got.objective
                    );
                }
            }
        }
    }
}

/// A model one probe sweep cannot finish. `x = 1` is impossible (`c ≥ x` and `c + x ≤ 1`), which
/// probing `x` finds. `y = 1` is impossible only once `x = 0` is known: it forces `a = 0`, then
/// `2e + 2x + 2f ≥ 3` needs two of `e`, `x`, `f`, and `e + f ≤ 1`. While `x` is free that
/// propagates nothing, and `y`, which is in the most rows, is probed before `x`. So the first
/// sweep fixes `x` and a sweep of the model it leaves fixes `y`. A strongly correlated knapsack
/// beside it gives the search a tree, so that it is still running when each probe ends.
fn two_sweeps() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let logic: Vec<_> = ["y", "x", "a", "e", "f", "c", "d0", "d1"]
        .iter()
        .map(|name| b.add_var((*name).to_string(), 0.0, 0.0, 1.0))
        .collect();
    let (y, x, a, e, f, c, d0, d1) = (
        logic[0], logic[1], logic[2], logic[3], logic[4], logic[5], logic[6], logic[7],
    );
    let inf = f64::INFINITY;
    b.add_constraint(
        "q1",
        &[(a, 2.0), (e, 2.0), (x, 2.0), (f, 2.0), (y, -3.0)],
        0.0,
        inf,
    );
    b.add_constraint("q2", &[(a, 1.0), (y, 1.0)], -inf, 1.0);
    b.add_constraint("q3", &[(e, 1.0), (f, 1.0), (y, 1.0)], -inf, 2.0);
    b.add_constraint("r4", &[(c, 1.0), (x, -1.0)], 0.0, inf);
    b.add_constraint("r5", &[(c, 1.0), (x, 1.0)], -inf, 1.0);
    // Two rows that hold for every point: they only put `y` in more rows than `x`.
    b.add_constraint("pad0", &[(y, 1.0), (d0, 1.0)], -inf, 2.0);
    b.add_constraint("pad1", &[(y, 1.0), (d1, 1.0)], -inf, 2.0);
    let items = 30;
    let mut row = Vec::new();
    let mut total = 0.0;
    for i in 0..items {
        let w = 20.0 + ((i * 7) % 13) as f64;
        let k = b.add_var(format!("k{i}"), w + 5.0, 0.0, 1.0);
        row.push((k, w));
        total += w;
    }
    b.add_constraint("knapsack", &row, -inf, (total / 2.0).floor() + 0.5);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; logic.len() + items];
    lp
}

/// The mechanism runs: on [`two_sweeps`], with one racing probe and any fixing restarting the
/// search, the search restarts at most once without the option, and twice with it in some solve.
/// A probe that ends after its search has nothing to restart, and on two loaded cores most
/// solves end that way (about one in eight restarts twice there), so the solves repeat until
/// one does, for at most half a minute. The optimum is the same either way.
#[test]
fn a_restarted_search_probes_again_and_restarts_on_what_it_finds() {
    let lp = two_sweeps();
    let solve = |again: bool| {
        mip::solve(
            &lp,
            &mip::Options {
                workers: Some(3),
                // The restart's presolve would fix `y` by its own rules; the probe is what is
                // being tested.
                presolve: false,
                probing_race: true,
                // One probe, most rows first: a second probe in the other order would probe `x`
                // before `y` and find both in one sweep.
                probing_both_orders: false,
                restart_probe_again: again,
                probing_restart_min_fixed_share: 1e-9,
                node_limit: Some(2_000_000),
                ..mip::Options::default()
            },
        )
    };
    let without = solve(false);
    assert_eq!(without.status, mip::Status::Optimal);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let mut most = 0;
    let mut solves = 0;
    while most < 2 && std::time::Instant::now() < deadline {
        solves += 1;
        let off = solve(false);
        assert!(
            off.restarts <= 1,
            "{} restarts without the option",
            off.restarts
        );
        let on = solve(true);
        assert_eq!(on.status, mip::Status::Optimal);
        assert!(
            (on.objective - without.objective).abs() <= 1e-9,
            "{} with the option against {}",
            on.objective,
            without.objective
        );
        most = most.max(on.restarts);
    }
    assert!(
        most >= 2,
        "none of {solves} solves restarted twice with the option: {most}"
    );
}

/// Arm 6: the root restart's reduced-cost fixing repeated until it fixes nothing new
/// ([`mip::Options::restart_rcf_until_stable`]) proves the enumerated optimum on twenty 12-item
/// knapsacks and 60 random pure-integer models at one racer and at three, and on the knapsacks at
/// one racer the repeated rounds run.
#[test]
fn a_restart_whose_fixing_repeats_until_stable_proves_the_enumerated_optimum() {
    let mut rng = Lcg(3613);
    let mut models = Vec::new();
    for _ in 0..60 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        models.push((integer_mip(&mut rng, n, m), false));
    }
    for _ in 0..20 {
        models.push((knapsack(&mut rng, 12), true));
    }
    let mut rounds = 0u64;
    for (model, (lp, is_knapsack)) in models.iter().enumerate() {
        let want = enumerated_optimum(lp);
        for racers in [1, 3] {
            let got = mip::solve(
                lp,
                &mip::Options {
                    workers: Some(racers),
                    restart: true,
                    // Any root fixing restarts.
                    restart_min_fixed_share: 1e-9,
                    restart_rcf_until_stable: true,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                }
                .with_brancher(
                    mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                ),
            );
            let what = format!("model {model}, {racers} racers");
            match want {
                None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                Some(z) => {
                    assert_eq!(got.status, mip::Status::Optimal, "{what}");
                    assert!(
                        (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                        "{what}: {} against the enumerated {z}",
                        got.objective
                    );
                }
            }
            if *is_knapsack && racers == 1 {
                rounds += got.restart_rcf_rounds;
            }
        }
    }
    assert!(
        rounds > 0,
        "the repeated fixing never re-solved a knapsack's root"
    );
}

/// The two rules that keep a restart from firing ([`mip::Options::restart_point_missing`],
/// [`mip::Options::restart_same_incumbent`]), both off: the search proves the enumerated
/// optimum on 120 random pure-integer models at one racer and at three, and on twenty
/// 40-item knapsacks keeps the optimum of the search without restarts while holding some of
/// its restarts.
#[test]
fn the_restart_rules_keep_the_enumerated_optimum() {
    let held = |lp: &Model, racers: usize| {
        mip::solve(
            lp,
            &mip::Options {
                workers: Some(racers),
                restart_min_fixed_share: 1e-9,
                restart_point_missing: false,
                restart_same_incumbent: false,
                node_limit: Some(50_000),
                ..mip::Options::default()
            }
            .with_brancher(
                mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
            ),
        )
    };
    let mut rng = Lcg(3759);
    for model in 0..120 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for racers in [1, 3] {
            let got = held(&lp, racers);
            let what = format!("model {model}, {racers} racers");
            match want {
                None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                Some(z) => {
                    assert_eq!(got.status, mip::Status::Optimal, "{what}");
                    assert!(
                        (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                        "{what}: {} against the enumerated {z}",
                        got.objective
                    );
                }
            }
        }
    }
    let (mut on_restarts, mut off_restarts) = (0, 0);
    for model in 0..20 {
        let lp = knapsack(&mut rng, 40);
        let base = run(&lp, 1, true, false);
        let on = run(&lp, 1, true, true);
        let off = held(&lp, 1);
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        assert!(
            (off.objective - base.objective).abs() <= 1e-6 * base.objective.abs().max(1.0),
            "model {model}: {} with the rules, {} without restarts",
            off.objective,
            base.objective
        );
        on_restarts += on.restarts;
        off_restarts += off.restarts;
    }
    // Non-vacuity: at one racer the rules hold some of the restarts the shipped trigger fires
    // (14 without them, 9 with them when written).
    assert!(
        off_restarts < on_restarts,
        "the rules held no restart: {off_restarts} with them, {on_restarts} without"
    );
}

/// Counts the restarts the progress log reports ([`mip::reporter::Phase::Restart`]) and the roots
/// it calls restarted.
#[derive(Default)]
struct RestartLines(u32, u32);

impl mip::reporter::Reporter for RestartLines {
    const ACTIVE: bool = true;

    fn on_phase(&mut self, phase: &mip::reporter::Phase, _elapsed: f64) {
        match phase {
            mip::reporter::Phase::Restart { .. } => self.0 += 1,
            mip::reporter::Phase::Root { restarted: true } => self.1 += 1,
            _ => {}
        }
    }
}

/// The progress log reports every restart: the root fixing's, decided at the root, and the
/// racing probe's, decided at a checkpoint in the tree. On the knapsacks of arms 3 and 4 the
/// count of restart lines is the search's count of restarts, no first root is called restarted,
/// and both ways restart somewhere.
#[test]
fn the_log_reports_every_restart_at_the_root_and_from_the_tree() {
    let mut rng = Lcg(91);
    let mut at_root = 0;
    for model in 0..20 {
        let lp = knapsack(&mut rng, 40);
        let mut lines = RestartLines::default();
        let sol = mip::solve_reported(
            &lp,
            &mip::Options {
                workers: Some(1),
                restart: true,
                restart_min_fixed_share: 1e-9,
                node_limit: Some(50_000),
                ..mip::Options::default()
            },
            &mut lines,
        );
        assert_eq!(lines.0, sol.restarts, "model {model}: the root's restarts");
        assert!(
            lines.1 <= sol.restarts,
            "model {model}: a first root called restarted"
        );
        at_root += sol.restarts;
    }
    let mut rng = Lcg(77);
    let mut from_tree = 0;
    for model in 0..20 {
        let lp = knapsack_with_a_probe_fixing(&mut rng, 40);
        let mut lines = RestartLines::default();
        let sol = mip::solve_reported(
            &lp,
            &mip::Options {
                // A racer probes beside the root, and its fixing restarts the search from the
                // tree's checkpoint, as in arm 4.
                workers: Some(3),
                presolve: false,
                clique_cuts: false,
                closed_root: false,
                restart: false,
                probing_restart_min_fixed_share: 1e-9,
                node_limit: Some(50_000),
                ..mip::Options::default()
            },
            &mut lines,
        );
        assert_eq!(lines.0, sol.restarts, "model {model}: the probe's restarts");
        assert!(
            lines.1 <= sol.restarts,
            "model {model}: a first root called restarted"
        );
        from_tree += sol.restarts;
    }
    // The root fixing decided at a better incumbent in the tree: no heuristic offers a point at
    // the root, so the root's restart waits for the tree's first incumbent.
    let mut rng = Lcg(2025);
    let mut deferred = 0;
    for model in 0..20 {
        let lp = knapsack(&mut rng, 30);
        let mut lines = RestartLines::default();
        let sol = mip::solve_reported(
            &lp,
            &mip::Options {
                workers: Some(1),
                presolve: false,
                root_cuts: false,
                fix_propagate: false,
                pumps: vec![],
                feasibility_jump: false,
                local_mip: false,
                // The closed-root phase (off by default) holds the lone racer's root heuristics
                // back, so the restart is decided at the tree's first incumbent.
                closed_root: true,
                restart: true,
                restart_min_fixed_share: 1e-9,
                node_limit: Some(50_000),
                ..mip::Options::default()
            },
            &mut lines,
        );
        assert_eq!(lines.0, sol.restarts, "model {model}: the tree's restarts");
        assert!(
            lines.1 <= sol.restarts,
            "model {model}: a first root called restarted"
        );
        deferred += sol.restarts;
    }
    assert!(
        at_root > 0 && from_tree > 0 && deferred > 0,
        "root {at_root}, probe {from_tree}, deferred {deferred}"
    );
}
