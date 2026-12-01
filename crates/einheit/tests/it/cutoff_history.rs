//! The cutoff history's correctness gate (`mip.branching.reliability.cutoff_history`): with the
//! cutoff term in the score, every model proves the optimum it proves without them, at one racer and
//! repeatedly at four, on knapsacks with an objective and on ones without, where the history
//! alone orders the candidates.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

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

/// A correlated 0-1 knapsack with `m` rows at half the row weight; with `zero_obj` its
/// objective is zero and a covering row asks for half the items, so every pseudocost is zero and
/// the history alone tells the columns apart.
fn knapsack(n: usize, m: usize, seed: u64, zero_obj: bool) -> Model {
    let mut rng = Lcg(seed);
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let w: Vec<Vec<f64>> = (0..m)
        .map(|_| (0..n).map(|_| rng.int(3, 99) as f64).collect())
        .collect();
    let vars: Vec<_> = (0..n)
        .map(|j| {
            let c = if zero_obj { 0.0 } else { w[0][j] + 10.0 };
            b.add_var(format!("x{j}"), c, 0.0, 1.0)
        })
        .collect();
    for (i, wi) in w.iter().enumerate() {
        let row: Vec<_> = vars.iter().zip(wi).map(|(&v, &c)| (v, c)).collect();
        let cap = (row.iter().map(|(_, w)| w).sum::<f64>() / 2.0).floor();
        b.add_constraint(format!("cap{i}"), &row, f64::NEG_INFINITY, cap);
    }
    if zero_obj {
        let all: Vec<_> = vars.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint("half", &all, (n / 2) as f64, f64::INFINITY);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

fn run(lp: &Model, racers: usize, cutoffs: bool) -> mip::Solution {
    let value = if cutoffs { "true" } else { "false" };
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(racers),
            node_limit: Some(50_000),
            root_lp: mip::RootLp::Dual,
            ..mip::Options::default()
        }
        .with_brancher(
            mip::BranchingRule::builtin(
                "reliability",
                &[("table", "racer"), ("cutoff_history", value)],
            )
            .unwrap(),
        ),
    )
}

#[test]
fn the_cutoff_history_proves_the_same_optimum() {
    for (k, lp) in (1..=3)
        .map(|s| knapsack(22, 2, s, false))
        .chain((1..=2).map(|s| knapsack(18, 2, s, true)))
        .enumerate()
    {
        let base = run(&lp, 1, false);
        assert!(
            matches!(base.status, mip::Status::Optimal | mip::Status::Infeasible),
            "model {k}: {:?}",
            base.status
        );
        for (racers, reps) in [(1, 1), (4, 3)] {
            for rep in 0..reps {
                let got = run(&lp, racers, true);
                assert_eq!(
                    got.status, base.status,
                    "model {k}, {racers} racers, run {rep}"
                );
                if base.status == mip::Status::Optimal {
                    assert!(
                        (got.objective - base.objective).abs()
                            <= 1e-9 * base.objective.abs().max(1.0),
                        "model {k}, {racers} racers, run {rep}: {} against {}",
                        got.objective,
                        base.objective
                    );
                }
            }
        }
    }
}
