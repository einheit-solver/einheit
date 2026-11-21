//! **The route's race prices its rounds by work** (`ReoptDualForm::Auto`, the small-basis
//! route). On a model with more rows than columns the dive's first child is raced on both forms —
//! the shipped child and the small-basis child on the model's LP dual — in rounds of equal work
//! (`Solution::work`, the deterministic count of the elements each arm's solves, PRICE passes and
//! scans touch), the target doubling each round, and the form that concludes first takes the dive.
//!
//! What the gate holds the race to:
//!
//! - **the count is deterministic and grows with the solve** — the same solve reports the same
//!   work, and a solve cut short reports less than the whole;
//! - **the loser never out-spends the round structure** — a shipped child that wins leaves the
//!   dual form at most its own work (the dual form ran the previous round's target, which the
//!   shipped child passed without concluding), and a dual form that wins leaves the shipped child
//!   at most twice its work or only the first round's pivots. A race that gave the dual form
//!   `m / n` pivots for each shipped one broke the first on every tall model whose dual-form pivot
//!   is not `m / n` times cheaper;
//! - **the race decides the same way every run**, on the same counts;
//! - **the shipped arm pivots as if it had never been raced** — paused at each round's cut and
//!   resumed in place, so where the cuts fall never moves its path;
//! - **every node reaches the cold solve's optimum**, whichever form the race chose.
//!
//! The hard-tier arm replays the measured case: MIPLIB's `neos-1122047` (57,791 rows by 5,100
//! columns), whose first child the shipped form solves in about 3,000 pivots while the dual form
//! needs tens of thousands. Fetched by `cargo run -p einheit --example fetch_test_instances`.

use crate::common;

use common::find_in_cache;
use einheit::lp::simplex::{PresolveMode, ReoptDualForm};
use einheit::lp::solution::ReoptForm;
use einheit::lp::{
    BasisStatus, Driver, LpReopt, Model, Options, Sense, Solution, Status, WarmStart, solve,
};
use einheit::model::ModelBuilder;
use einheit::model::mps::parse_mps;

/// The shipped child's pivots in the race's first round (the route's `RACE_FIRST_CHUNK`): the
/// one round whose shipped spend is not tied to the dual form's.
const FIRST_ROUND_PIVOTS: u64 = 32;

fn dual_opts() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

fn route_opts() -> Options {
    Options {
        reopt_dual_form: ReoptDualForm::Auto,
        ..dual_opts()
    }
}

/// A tall LP drawn from `seed`: `n` boxed columns and `m` packing rows `Σ a_ij x_j ≤ b_i` with
/// positive coefficients on about two columns in five, maximizing a positive objective — feasible
/// at the origin and bounded, with its optimum against many rows at once.
fn tall_lp(seed: u64, n: usize, m: usize) -> Model {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut b = ModelBuilder::new().named("RACE_BY_WORK_TALL");
    b.sense(Sense::Maximize);
    let vars: Vec<_> = (0..n)
        .map(|j| {
            let cost = 1.0 + 9.0 * next();
            let upper = 1.0 + (3.0 * next()).floor();
            b.add_var(format!("x{j}"), cost, 0.0, upper)
        })
        .collect();
    for i in 0..m {
        // a column joins the row on one draw, and its coefficient takes the next.
        let mut terms = Vec::new();
        for &v in &vars {
            if next() < 0.4 {
                terms.push((v, 0.5 + 4.5 * next()));
            }
        }
        if terms.is_empty() {
            terms.push((vars[i % n], 1.0));
        }
        let rhs = 2.0 + 18.0 * next();
        b.add_constraint(format!("r{i}"), &terms, f64::NEG_INFINITY, rhs);
    }
    b.build().expect("the tall model is valid")
}

/// A sparse tall LP drawn from `seed`: `n` columns in `[0, 1]` and `m` rows each touching two
/// distinct columns, `x_i + x_j ≤ b` with `b` in `[1, 2)` — the shape of a tall node relaxation whose
/// LP dual has the small basis and the cheap pivot, where the dual form wins its race.
fn sparse_tall_lp(seed: u64, n: usize, m: usize) -> Model {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut b = ModelBuilder::new().named("RACE_BY_WORK_SPARSE");
    b.sense(Sense::Maximize);
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), 1.0 + 9.0 * next(), 0.0, 1.0))
        .collect();
    for i in 0..m {
        let a = ((next() * n as f64) as usize).min(n - 1);
        let mut c = ((next() * n as f64) as usize).min(n - 1);
        if c == a {
            c = (a + 1) % n;
        }
        let rhs = 1.0 + next();
        b.add_constraint(
            format!("r{i}"),
            &[(vars[a], 1.0), (vars[c], 1.0)],
            f64::NEG_INFINITY,
            rhs,
        );
    }
    b.build().expect("the sparse tall model is valid")
}

/// A degenerate tall LP drawn from `seed`: `n` columns and `m` packing rows, each column in a row
/// on one draw in twenty, with small integer costs, bounds, coefficients and right-hand sides, so
/// the vertices tie and the dual simplex's path turns on its perturbation, its shifts and its
/// maintained reduced costs — the state a re-entry drops.
fn degenerate_tall_lp(seed: u64, n: usize, m: usize) -> Model {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut b = ModelBuilder::new().named("RACE_BY_WORK_DEGENERATE");
    b.sense(Sense::Maximize);
    let vars: Vec<_> = (0..n)
        .map(|j| {
            let cost = 1.0 + (3.0 * next()).floor();
            let upper = 1.0 + (3.0 * next()).floor();
            b.add_var(format!("x{j}"), cost, 0.0, upper)
        })
        .collect();
    for i in 0..m {
        let mut terms = Vec::new();
        for &v in &vars {
            if next() < 0.05 {
                terms.push((v, 1.0 + (3.0 * next()).floor()));
            }
        }
        if terms.is_empty() {
            terms.push((vars[i % n], 1.0));
        }
        let rhs = 2.0 + (10.0 * next()).floor();
        b.add_constraint(format!("r{i}"), &terms, f64::NEG_INFINITY, rhs);
    }
    b.build().expect("the degenerate tall model is valid")
}

/// The dive the gate walks: the first child halves the value the root gives every column it
/// leaves off its lower bound (an upper bound at half the root's value, so the child moves far
/// from its parent and needs more than one round of pivots), the second also fixes the first such
/// column at its lower bound.
fn dive_of(lp: &Model, root: &Solution) -> Vec<Vec<(usize, f64, f64)>> {
    let moved: Vec<usize> = (0..lp.num_cols())
        .filter(|&j| root.x[j] > lp.col_lower[j] + 1e-6)
        .collect();
    if moved.is_empty() {
        return Vec::new();
    }
    let first: Vec<(usize, f64, f64)> = moved
        .iter()
        .map(|&j| (j, lp.col_lower[j], 0.5 * root.x[j]))
        .collect();
    let mut second = first.clone();
    second[0].2 = lp.col_lower[moved[0]];
    vec![first, second]
}

fn cold(lp: &Model, bounds: &[(usize, f64, f64)]) -> Solution {
    let mut node = lp.clone();
    for &(j, lo, hi) in bounds {
        node.col_lower[j] = lo;
        node.col_upper[j] = hi;
    }
    solve(&node, &dual_opts())
}

/// Walk `nodes` on a fresh handle under the route, the root's pivots and edge weights handed over
/// as the CLI's `--dive` hands them.
fn walk(lp: &Model, root: &Solution, nodes: &[Vec<(usize, f64, f64)>]) -> Vec<Solution> {
    walk_under(lp, root, nodes, &route_opts())
}

/// [`walk`] under `opts`.
fn walk_under(
    lp: &Model,
    root: &Solution,
    nodes: &[Vec<(usize, f64, f64)>],
    opts: &Options,
) -> Vec<Solution> {
    let mut handle = LpReopt::new();
    handle.set_root_pivots(root.iters);
    if let Some(w) = &root.dse_weights {
        handle.set_root_edge_weights(w, &root.basic_vars, lp.num_cols() + lp.num_rows());
    }
    let mut parent = root.var_status.clone();
    let mut out = Vec::new();
    for bounds in nodes {
        let warm = WarmStart {
            basis: &parent,
            bound_changes: bounds,
        };
        let sol = handle.reoptimize(lp, &warm, opts);
        if sol.status == Status::Optimal {
            parent = sol.var_status.clone();
        }
        out.push(sol);
    }
    out
}

/// How far an arm can run past its round's work: it stops at the first loop top past the cap, so
/// by at most one pivot and one re-entry, each a handful of passes over the matrix, the rows and
/// the columns of the larger form.
fn overshoot(lp: &Model) -> u64 {
    (16 * (lp.nnz() + 2 * (lp.num_rows() + lp.num_cols()))) as u64
}

/// The round structure's bound on the losing arm, for a raced first child `first`.
fn assert_loser_within_the_round(lp: &Model, first: &Solution, what: &str) {
    let own = first.work;
    let other = first
        .reopt_race_work
        .expect("a raced child reports the other arm's work");
    let other_pivots = first.reopt_race.expect("...and its pivots");
    let slack = overshoot(lp);
    match first.reopt_form {
        Some(ReoptForm::Primal) => assert!(
            other <= own + slack,
            "{what}: the shipped child won with work {own} ({} pivots), yet the dual form spent \
             {other} ({other_pivots} pivots) — more than the winner plus one pivot's overshoot \
             ({slack})",
            first.iters
        ),
        Some(ReoptForm::Dual) => assert!(
            other_pivots <= FIRST_ROUND_PIVOTS || other <= 2 * own + slack,
            "{what}: the dual form won with work {own} ({} pivots), yet the shipped child spent \
             {other} ({other_pivots} pivots) — past its first round and more than twice the \
             winner plus one pivot's overshoot ({slack})",
            first.iters
        ),
        None => panic!("{what}: a raced child names its form"),
    }
}

#[test]
fn the_work_count_is_deterministic_and_grows_with_the_solve() {
    let lp = tall_lp(7, 12, 120);
    let a = solve(&lp, &dual_opts());
    let b = solve(&lp, &dual_opts());
    assert_eq!(a.status, Status::Optimal);
    assert!(a.work > 0, "a solve that pivoted did work");
    assert_eq!(a.work, b.work, "the same solve reports the same work");
    assert!(
        a.iters > 2,
        "the fixture must pivot for the cut below to cut anything"
    );
    let cut = solve(
        &lp,
        &Options {
            max_iters: a.iters / 2,
            ..dual_opts()
        },
    );
    assert_eq!(cut.status, Status::IterationLimit);
    assert!(
        cut.work < a.work,
        "a solve cut at {} of {} pivots reports less work ({} against {})",
        cut.iters,
        a.iters,
        cut.work,
        a.work
    );
}

/// The sweep: dense packing models of aspect 10 (1,000 by 100), where the race goes either way,
/// and sparse two-column models of aspect 50 (3,000 by 60), where the dual form wins; two
/// children each. Every node reaches the cold optimum; every raced first child's loser stays
/// inside the round structure; the race reads the same counts twice; and the sweep holds a
/// shipped child that won past its first round and a dual form that won, so neither branch of the
/// bound is vacuous.
#[test]
fn the_race_gives_the_loser_no_more_work_than_its_rounds() {
    let (mut raced, mut shipped_past_first, mut dual_wins) = (0, 0, 0);
    for seed in 1..=12u64 {
        let lp = if seed <= 8 {
            tall_lp(seed, 100, 1000)
        } else {
            sparse_tall_lp(seed, 60, 3000)
        };
        let root = solve(&lp, &dual_opts());
        assert_eq!(root.status, Status::Optimal, "seed {seed}: root");
        let nodes = dive_of(&lp, &root);
        if nodes.is_empty() {
            continue;
        }
        let walked = walk(&lp, &root, &nodes);
        for (k, (sol, bounds)) in walked.iter().zip(&nodes).enumerate() {
            let reference = cold(&lp, bounds);
            assert_eq!(
                sol.status, reference.status,
                "seed {seed}, node {k}: the warm child and the cold solve disagree on status"
            );
            if reference.status == Status::Optimal {
                assert!(
                    (sol.objective - reference.objective).abs()
                        <= 1e-7 * (1.0 + reference.objective.abs()),
                    "seed {seed}, node {k}: objective {} against the cold {}",
                    sol.objective,
                    reference.objective
                );
            }
        }
        let first = &walked[0];
        if first.reopt_race_work.is_none() {
            continue;
        }
        raced += 1;
        eprintln!(
            "seed {seed}: {}x{} form {:?} pivots {} work {} | loser pivots {:?} work {:?}",
            lp.num_rows(),
            lp.num_cols(),
            first.reopt_form,
            first.iters,
            first.work,
            first.reopt_race,
            first.reopt_race_work
        );
        assert_loser_within_the_round(&lp, first, &format!("seed {seed}"));
        match first.reopt_form {
            Some(ReoptForm::Primal) if first.iters > FIRST_ROUND_PIVOTS => shipped_past_first += 1,
            Some(ReoptForm::Dual) => dual_wins += 1,
            _ => {}
        }
        // the same dive decides the same way on the same counts.
        let again = walk(&lp, &root, &nodes);
        assert_eq!(
            (again[0].reopt_form, again[0].iters, again[0].work),
            (first.reopt_form, first.iters, first.work),
            "seed {seed}: the race decided differently on a replay"
        );
        assert_eq!(
            (again[0].reopt_race, again[0].reopt_race_work),
            (first.reopt_race, first.reopt_race_work),
            "seed {seed}: the losing arm spent differently on a replay"
        );
    }
    assert!(raced >= 10, "the sweep raced {raced} first children");
    assert!(
        shipped_past_first > 0,
        "no shipped child won past the first round, so the dual form's work cap was never read"
    );
    assert!(
        dual_wins > 0,
        "the dual form never won, so its branch of the bound is vacuous"
    );
}

/// A raced dive equals the unraced one node for node: the same pivots, the same basis statement,
/// the same objective to the bit.
fn assert_same_dive(raced: &[Solution], unraced: &[Solution], what: &str) {
    assert_eq!(raced.len(), unraced.len(), "{what}: dive lengths");
    for (k, (r, u)) in raced.iter().zip(unraced).enumerate() {
        assert_eq!(r.status, u.status, "{what}, node {k}: status");
        assert_eq!(
            r.iters, u.iters,
            "{what}, node {k}: the raced child took {} shipped pivots, the unraced one {}",
            r.iters, u.iters
        );
        assert_eq!(
            r.objective.to_bits(),
            u.objective.to_bits(),
            "{what}, node {k}: objective {} against the unraced {}",
            r.objective,
            u.objective
        );
        assert!(
            r.var_status == u.var_status,
            "{what}, node {k}: the raced child ends on another basis than the unraced one"
        );
    }
}

/// **The shipped arm pivots as if it had never been raced.** A shipped child that wins its race
/// was paused at every round's cut and resumed in place, so the dive takes the path the unraced
/// dive (`ReoptDualForm::Off`) takes, node for node, wherever the work count puts the cuts. A
/// shipped arm that re-entered at each cut dropped its perturbation, its shifts and its maintained
/// reduced costs there and walked another path, which moved with every change to the count: on
/// this sweep it left the unraced path on five of ten first children.
#[test]
fn a_shipped_child_that_wins_its_race_pivots_as_the_unraced_child() {
    let off = Options {
        reopt_dual_form: ReoptDualForm::Off,
        ..dual_opts()
    };
    let mut cut = 0;
    for seed in 1..=10u64 {
        let lp = degenerate_tall_lp(seed, 300, 900);
        let root = solve(&lp, &dual_opts());
        assert_eq!(root.status, Status::Optimal, "seed {seed}: root");
        let nodes = dive_of(&lp, &root);
        if nodes.is_empty() {
            continue;
        }
        let raced = walk(&lp, &root, &nodes);
        if raced[0].reopt_form != Some(ReoptForm::Primal) {
            continue;
        }
        let unraced = walk_under(&lp, &root, &nodes, &off);
        assert_same_dive(&raced, &unraced, &format!("seed {seed}"));
        // the race cut the arm: it ran past its first round, and the dual form ran between.
        if raced[0].iters > FIRST_ROUND_PIVOTS && raced[0].reopt_race.is_some_and(|p| p > 0) {
            cut += 1;
        }
    }
    assert!(
        cut >= 2,
        "the sweep cut {cut} shipped arms mid-solve, so the resumption is barely exercised"
    );
}

/// The measured case of the resumption: `neos-1122047`'s seed-1 dive, whose first child the
/// shipped arm wins after many rounds. The re-entering arm took 3,519 pivots on it before the
/// forward solve's exact-zero stop and 4,327 after, against 3,051 unraced; resumed in place, it
/// takes the unraced child's pivots and the dive's later children follow.
#[test]
#[ignore = "a 57,791-row MIPLIB root and its dive — nightly --run-ignored all"]
fn the_shipped_arm_on_a_tall_root_pivots_as_the_unraced_child() {
    let Some(path) = find_in_cache("node-lp-work", "neos-1122047.mps") else {
        let note = "node-lp-work/neos-1122047.mps not found in the test instance cache — run \
                    `cargo run -p einheit --example fetch_test_instances` (or set \
                    EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_ALLOW_MISSING_INSTANCES").is_some(),
            "{note}"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let root = solve(&lp, &dual_opts());
    assert_eq!(root.status, Status::Optimal, "the root");
    let first = vec![(5099usize, 1.0, 1.0)];
    let second = vec![(5047usize, 1.0, 1.0), (5099, 1.0, 1.0)];
    let nodes = vec![first, second];
    let raced = walk(&lp, &root, &nodes);
    assert_eq!(
        raced[0].reopt_form,
        Some(ReoptForm::Primal),
        "the shipped arm wins this race"
    );
    assert!(
        raced[0].reopt_race.is_some_and(|p| p > FIRST_ROUND_PIVOTS),
        "the race ran past its first round, so the arm was cut"
    );
    let off = Options {
        reopt_dual_form: ReoptDualForm::Off,
        ..dual_opts()
    };
    let unraced = walk_under(&lp, &root, &nodes, &off);
    assert_same_dive(&raced, &unraced, "neos-1122047");
}

/// The measured case: `neos-1122047`'s first child (column 5,099 fixed at 1, the seed-1 dive of
/// the node benchmark). The shipped child concludes in about 3,000 pivots; a race that priced the
/// dual form at the row-count law walked it 22,847 pivots, seven times the winner's spend, before
/// the shipped child concluded. The race by work holds the loser to the round structure.
#[test]
#[ignore = "a 57,791-row MIPLIB root and its first child — nightly --run-ignored all"]
fn the_losing_form_spends_no_more_than_the_winner_on_a_tall_root() {
    let Some(path) = find_in_cache("node-lp-work", "neos-1122047.mps") else {
        let note = "node-lp-work/neos-1122047.mps not found in the test instance cache — run \
                    `cargo run -p einheit --example fetch_test_instances` (or set \
                    EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_ALLOW_MISSING_INSTANCES").is_some(),
            "{note}"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    assert!(
        lp.num_rows() > lp.num_cols(),
        "a tall root, so the child is raced"
    );
    let root = solve(&lp, &dual_opts());
    assert_eq!(root.status, Status::Optimal, "the root");
    assert!((root.objective - 161.0).abs() < 1e-6, "the root's optimum");
    let nodes = vec![vec![(5099usize, 1.0, 1.0)]];
    let walked = walk(&lp, &root, &nodes);
    let first = &walked[0];
    assert_eq!(first.status, Status::Optimal, "the first child");
    assert!(
        (first.objective - 161.0).abs() < 1e-6,
        "the first child's optimum, against the dive's reference"
    );
    assert_loser_within_the_round(&lp, first, "neos-1122047");
    // the pivots the losing form walked, in the counts the row-count race reported too.
    if first.reopt_form == Some(ReoptForm::Primal) {
        let dual_pivots = first.reopt_race.expect("raced");
        assert!(
            dual_pivots <= 2 * first.iters,
            "the dual form walked {dual_pivots} pivots beside the shipped child's {}",
            first.iters
        );
    }
}

fn basis_from_text(t: &str) -> Vec<BasisStatus> {
    t.trim()
        .chars()
        .map(|c| match c {
            'B' => BasisStatus::Basic,
            'L' => BasisStatus::NonbasicLower,
            'U' => BasisStatus::NonbasicUpper,
            'F' => BasisStatus::NonbasicFree,
            other => panic!("bad basis char {other:?}"),
        })
        .collect()
}

/// **A dive the race latched onto the dual form leaves it on a child that outspends the race.**
/// From the root basis an interior-point crossover left on `neos-1122047` (stored as a fixture),
/// the dual form wins the race on the seed-0 dive's first child (column 5,099 fixed at 1); the
/// second child (column 5,048 fixed at 1 too) is infeasible, and the dual form ground tens of
/// thousands of pivots on it to the time limit where the shipped form proves it infeasible in
/// under a thousand. The race measured the dual form on the first child only, so a latched child
/// gets the race's whole spend and is then decided by the shipped child.
#[test]
#[ignore = "a 57,791-row MIPLIB root and two children — nightly --run-ignored all"]
fn a_latched_dual_form_hands_a_child_that_outspends_the_race_to_the_shipped_child() {
    let Some(path) = find_in_cache("node-lp-work", "neos-1122047.mps") else {
        let note = "node-lp-work/neos-1122047.mps not found in the test instance cache — run \
                    `cargo run -p einheit --example fetch_test_instances` (or set \
                    EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_ALLOW_MISSING_INSTANCES").is_some(),
            "{note}"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let root = basis_from_text(include_str!("../fixtures/neos-1122047-ipm-root.basis"));
    assert_eq!(root.len(), lp.num_cols() + lp.num_rows());
    let opts = Options {
        // Far above the shipped child's pivots, far below what the dual form ground: an
        // iteration-limit exit is the stall.
        max_iters: 20_000,
        ..route_opts()
    };
    let mut handle = LpReopt::new();
    let first_changes = [(5099usize, 1.0, 1.0)];
    let first = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &root,
            bound_changes: &first_changes,
        },
        &opts,
    );
    assert_eq!(first.status, Status::Optimal, "the first child");
    assert_eq!(
        first.reopt_form,
        Some(ReoptForm::Dual),
        "the race no longer gives this dive to the dual form, so nothing here is latched"
    );
    let second_changes = [(5099usize, 1.0, 1.0), (5048, 1.0, 1.0)];
    let second = handle.reoptimize(
        &lp,
        &WarmStart {
            basis: &first.var_status,
            bound_changes: &second_changes,
        },
        &opts,
    );
    assert_eq!(
        second.status,
        Status::Infeasible,
        "the second child: {:?} after {} pivots",
        second.stop_reason,
        second.iters
    );
    assert_eq!(handle.latched_fallbacks(), 1, "the fallback never fired");
    assert_eq!(second.reopt_form, Some(ReoptForm::Primal));
}
