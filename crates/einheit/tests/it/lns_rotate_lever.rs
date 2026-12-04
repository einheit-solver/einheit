//! The neighbourhood rotation's lever gate ([`mip::Options::lns_rotate`]): the search with it
//! keeps the optimum of the search without it.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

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

/// A 0/1 knapsack of `n` items over two capacity rows.
fn knapsack(rng: &mut Lcg, n: usize) -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let w: Vec<i64> = (0..n).map(|_| rng.int(10, 60)).collect();
    let u: Vec<i64> = (0..n).map(|_| rng.int(10, 60)).collect();
    let vars: Vec<_> = (0..n)
        .map(|j| {
            let v = (w[j] * rng.int(70, 130) / 100) as f64;
            b.add_var(format!("x{j}"), v, 0.0, 1.0)
        })
        .collect();
    for (name, a) in [("cap", &w), ("vol", &u)] {
        let cap = a.iter().sum::<i64>() / 2;
        let row: Vec<_> = vars.iter().zip(a).map(|(&v, &a)| (v, a as f64)).collect();
        b.add_constraint(name, &row, f64::NEG_INFINITY, cap as f64);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

fn solve(lp: &Model, lns_rotate: bool) -> mip::Solution {
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(3),
            heuristic_queue: true,
            lns_rotate,
            node_limit: Some(200_000),
            ..mip::Options::default()
        },
    )
}

/// Same optimum with the rotation on as off on twenty 60-item two-row knapsacks.
#[test]
fn the_search_with_the_rotation_keeps_the_optimum() {
    let mut rng = Lcg(3780);
    for model in 0..20 {
        let lp = knapsack(&mut rng, 60);
        let off = solve(&lp, false);
        let on = solve(&lp, true);
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        assert_eq!(on.status, mip::Status::Optimal, "model {model}");
        assert!(
            (on.objective - off.objective).abs() <= 1e-6 * off.objective.abs().max(1.0),
            "model {model}: {} with the rotation, {} without",
            on.objective,
            off.objective
        );
    }
}
