//! Reduced-cost fixing's correctness gate ([`einheit::mip::redcost`],
//! [`mip::Options::reduced_cost_fixing`]):
//!
//! 1. **No point better than the cutoff is ever removed.** On small random pure-integer models
//!    every integer point of a node box is enumerated. The box's LP is solved, its duals are
//!    certified, and the box is fixed against a cutoff: every feasible point of the box whose
//!    objective beats the cutoff is still inside, and a box declared empty holds none.
//! 2. **The search proves the enumerated optimum** with reduced-cost fixing on, with propagation
//!    on and off, at one racer and at four.
//! 3. **The mechanism runs.** On knapsacks, the columns it fixes are ones the search would
//!    otherwise branch on: fewer nodes to the same optimum.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Options, PresolveMode, Sense, Status, VarType, solve};
use einheit::mip;
use einheit::mip::propagate::{NodeBox, Tolerances};
use einheit::mip::redcost::Certificate;
use einheit::model::ModelBuilder;

const TOL: Tolerances = Tolerances {
    feas: 1e-6,
    int: 1e-6,
};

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
fn random_box(rng: &mut Lcg, lp: &Model) -> (Vec<f64>, Vec<f64>) {
    let mut lo = lp.col_lower.clone();
    let mut hi = lp.col_upper.clone();
    for j in 0..lp.num_cols() {
        match rng.int(0, 5) {
            0 => {
                let v = rng.int(lo[j] as i64, hi[j] as i64) as f64;
                (lo[j], hi[j]) = (v, v);
            }
            1 => lo[j] = rng.int(lo[j] as i64, hi[j] as i64) as f64,
            2 => hi[j] = rng.int(lo[j] as i64, hi[j] as i64) as f64,
            _ => {}
        }
    }
    (lo, hi)
}

/// Arm 1: on 800 random models, the root box and a random node box each: the box's LP solved
/// (presolve off, so its duals are the model's), certified, and fixed against a cutoff drawn
/// from just below the LP bound to past the worst feasible point's key. Every feasible point
/// that beats the cutoff stays in the box, and an emptied box holds none.
#[test]
fn reduced_cost_fixing_never_removes_a_point_that_beats_the_cutoff() {
    let mut rng = Lcg(1983);
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let (mut boxes, mut fixed, mut emptied, mut refused) = (0u64, 0u64, 0u64, 0u64);
    for _ in 0..800 {
        let n = rng.int(3, 6) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        for node in [false, true] {
            let (lo, hi) = if node {
                random_box(&mut rng, &lp)
            } else {
                (lp.col_lower.clone(), lp.col_upper.clone())
            };
            let mut sub = lp.clone();
            sub.col_lower.clone_from(&lo);
            sub.col_upper.clone_from(&hi);
            let sol = solve(&sub, &opts);
            if sol.status != Status::Optimal {
                continue;
            }
            let z = dir(&lp) * sol.objective;
            let points = feasible_points(&lp, &lo, &hi);
            let worst = points.iter().map(|p| key(&lp, p)).fold(z + 1.0, f64::max);
            for _ in 0..4 {
                boxes += 1;
                // A cutoff from just below the LP bound to past the worst point, on the half-grid
                // so some points sit exactly at it.
                let steps = ((worst - z) * 2.0).ceil().max(1.0) as i64;
                let cutoff = (z * 2.0).floor() / 2.0 + rng.int(-1, steps + 1) as f64 / 2.0;
                let mut cert = Certificate::new();
                if !cert.certify(&lp, dir(&lp), &sol.row_duals, &sol.x, &lo, &hi, 1e-7) {
                    refused += 1;
                    continue;
                }
                assert!(
                    cert.bound() <= z + 1e-7 * z.abs().max(1.0),
                    "the Lagrangian bound {} exceeds the LP bound {z}",
                    cert.bound()
                );
                let mut nb = NodeBox::new(&lp);
                let trail: Vec<_> = (0..n).map(|j| (j, lo[j], hi[j])).collect();
                nb.load(&trail);
                let beats: Vec<&Vec<i64>> =
                    points.iter().filter(|p| key(&lp, p) < cutoff).collect();
                match cert.fix(&mut nb, cutoff, TOL) {
                    Ok(moved) => {
                        fixed += u64::from(moved > 0);
                        for p in &beats {
                            for (j, &v) in p.iter().enumerate() {
                                let v = v as f64;
                                assert!(
                                    v >= nb.lower()[j] && v <= nb.upper()[j],
                                    "point {p:?} (key {} < cutoff {cutoff}) cut off at column \
                                     {j}: [{}, {}]",
                                    key(&lp, p),
                                    nb.lower()[j],
                                    nb.upper()[j]
                                );
                            }
                        }
                    }
                    Err(_) => {
                        emptied += 1;
                        assert!(
                            beats.is_empty(),
                            "box declared empty while {} points beat cutoff {cutoff}",
                            beats.len()
                        );
                    }
                }
            }
        }
    }
    eprintln!("{boxes} boxes: {fixed} tightened, {emptied} emptied, {refused} refused");
    assert!(fixed >= 500, "only {fixed} boxes tightened");
    assert!(emptied > 0, "no box was ever emptied");
}

fn run(lp: &Model, racers: usize, rcf: bool, propagation: bool) -> mip::Solution {
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(racers),
            reduced_cost_fixing: rcf,
            propagation,
            // Far above any model here: a fixing that loses a bound makes the search run away,
            // and this turns that into a failed status instead of a hung test.
            node_limit: Some(50_000),
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap()),
    )
}

fn enumerated_optimum(lp: &Model) -> Option<f64> {
    feasible_points(lp, &lp.col_lower, &lp.col_upper)
        .iter()
        .map(|p| key(lp, p))
        .fold(None, |best, v| Some(best.map_or(v, |b: f64| b.min(v))))
        .map(|k| dir(lp) * k)
}

/// Arm 2: the search with reduced-cost fixing on proves the enumerated optimum (or
/// infeasibility) on 150 random pure-integer models, at one racer and at four, with
/// propagation on and off.
#[test]
fn the_search_with_reduced_cost_fixing_proves_the_enumerated_optimum() {
    let mut rng = Lcg(1988);
    let mut tightened = 0u64;
    for model in 0..150 {
        let n = rng.int(3, 7) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for (racers, propagation) in [(1, false), (1, true), (4, false), (4, true)] {
            let got = run(&lp, racers, true, propagation);
            let what = format!("model {model}, {racers} racers, propagation {propagation}");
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
            tightened += got.rcf_tightenings + got.rcf_root_tightenings;
        }
    }
    eprintln!("{tightened} bounds tightened by reduced cost");
    assert!(tightened > 0, "reduced-cost fixing never tightened a bound");
}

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

/// Arm 3: on twenty 30-item knapsacks at one racer (deterministic node counts), reduced-cost
/// fixing reaches the same optimum in fewer nodes in total, and fixes columns: an item whose
/// reduced cost exceeds the gap cannot change sides below the node that proved it, so the search
/// never branches on it there.
#[test]
fn reduced_cost_fixing_spares_the_branchings_on_the_columns_it_fixes() {
    let mut rng = Lcg(1954);
    let (mut off_nodes, mut on_nodes) = (0u64, 0u64);
    let (mut node_tightened, mut root_tightened) = (0u64, 0u64);
    for model in 0..20 {
        let lp = knapsack(&mut rng, 30);
        // One racer: node counts are compared, so the search must be deterministic.
        let off = run(&lp, 1, false, false);
        let on = run(&lp, 1, true, false);
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        assert_eq!(on.status, mip::Status::Optimal, "model {model}");
        assert!(
            (on.objective - off.objective).abs() < 1e-6,
            "model {model}: {} with fixing, {} without",
            on.objective,
            off.objective
        );
        off_nodes += off.nodes;
        on_nodes += on.nodes;
        node_tightened += on.rcf_tightenings;
        root_tightened += on.rcf_root_tightenings;
    }
    eprintln!(
        "nodes {off_nodes} without, {on_nodes} with; {node_tightened} node and \
         {root_tightened} global bounds tightened"
    );
    // Each source fires on its own: the node LPs' duals and the root's.
    assert!(node_tightened > 0, "no node LP fixed a column");
    assert!(
        root_tightened > 0,
        "the root's reduced costs fixed no column"
    );
    assert!(
        on_nodes < off_nodes,
        "{on_nodes} nodes with fixing, {off_nodes} without"
    );
}
