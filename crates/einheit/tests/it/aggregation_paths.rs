//! Longer aggregation paths with more than one cut a path
//! (`mip.cuts.aggregation.max_steps`, `mip.cuts.aggregation.cuts_per_path`): the correctness gate.
//!
//! 1. **The search proves the same optimum** with twelve steps and four cuts a path as with the
//!    shipped one cut over five steps, on random single-item lot-sizing models with free
//!    inventory, at one racer and at four.
//! 2. **The setting fires**: on those models the loop separates more aggregated cuts with it.

#![cfg(feature = "mip")]

use einheit::lp::{Model, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// Single-item lot-sizing over `demand.len()` periods: production `x_t ≤ cap·y_t`, inventory
/// `s_t` at no cost, `s_{t-1} + x_t − s_t = d_t`.
fn lot_sizing(demand: &[f64], unit: &[f64], setup: f64, cap: f64) -> Model {
    let n = demand.len();
    let mut b = ModelBuilder::new();
    let x: Vec<_> = (0..n)
        .map(|t| b.add_var(format!("x{t}"), unit[t], 0.0, f64::INFINITY))
        .collect();
    let s: Vec<_> = (0..n)
        .map(|t| b.add_var(format!("s{t}"), 0.0, 0.0, f64::INFINITY))
        .collect();
    let y: Vec<_> = (0..n)
        .map(|t| b.add_var(format!("y{t}"), setup, 0.0, 1.0))
        .collect();
    for t in 0..n {
        let mut terms = vec![(x[t], 1.0), (s[t], -1.0)];
        if t > 0 {
            terms.push((s[t - 1], 1.0));
        }
        b.add_constraint(format!("bal{t}"), &terms, demand[t], demand[t]);
        b.add_constraint(
            format!("vub{t}"),
            &[(x[t], 1.0), (y[t], -cap)],
            f64::NEG_INFINITY,
            0.0,
        );
    }
    let mut lp = b.build().unwrap();
    lp.col_type = (0..lp.num_cols())
        .map(|j| {
            if j >= 2 * n {
                VarType::Binary
            } else {
                VarType::Continuous
            }
        })
        .collect();
    lp
}

fn opts(long: bool, racers: usize) -> mip::Options {
    mip::Options {
        workers: Some(racers),
        aggregation_max_steps: if long {
            12
        } else {
            mip::Options::default().aggregation_max_steps
        },
        aggregation_cuts_per_path: if long { 4 } else { 1 },
        // The arms compare paths through the stock chains; the kept-row substitution takes the
        // stocks out of the model before the root, so it stays off here.
        presolve_keep_row: false,
        ..mip::Options::default()
    }
}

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

    fn pick(&mut self, from: &[f64]) -> f64 {
        from[(self.next() % from.len() as u64) as usize]
    }
}

/// Arms 1 and 2.
#[test]
fn longer_paths_prove_the_same_optimum_and_separate_more() {
    let mut rng = Lcg(42);
    let (mut short_cuts, mut long_cuts) = (0u64, 0u64);
    for model in 0..40 {
        let periods = 6 + (rng.next() % 7) as usize;
        let demand: Vec<f64> = (0..periods)
            .map(|_| rng.pick(&[318.5, 402.5, 402.5, 861.0, 120.0]))
            .collect();
        let unit: Vec<f64> = (0..periods)
            .map(|_| rng.pick(&[2.92, 2.96, 3.04, 3.12]))
            .collect();
        let setup = rng.pick(&[150.0, 250.0, 800.0]);
        let cap = rng.pick(&[900.0, 1200.0, 2500.0, 4500.0]);
        let lp = lot_sizing(&demand, &unit, setup, cap);
        for racers in [1, 4] {
            let short = mip::solve(&lp, &opts(false, racers));
            let long = mip::solve(&lp, &opts(true, racers));
            let what = format!("model {model}, {racers} racers");
            assert_eq!(short.status, mip::Status::Optimal, "{what}");
            assert_eq!(long.status, mip::Status::Optimal, "{what}");
            assert!(
                (short.objective - long.objective).abs() <= 1e-6 * short.objective.abs().max(1.0),
                "{what}: long {} against short {}",
                long.objective,
                short.objective
            );
            short_cuts += short.root_cuts_agg;
            long_cuts += long.root_cuts_agg;
        }
    }
    eprintln!("aggregated cuts kept: short {short_cuts}, long {long_cuts}");
    assert!(
        long_cuts > short_cuts,
        "short {short_cuts}, long {long_cuts}"
    );
}
