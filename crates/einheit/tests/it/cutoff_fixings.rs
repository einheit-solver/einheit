//! The cutoff probe's bounds kept at every node ([`mip::Options::probing_cutoff_fixings`]): the
//! correctness gate.
//!
//! 1. **The search proves the enumerated optimum with it on**, on random binary models of
//!    knapsack and packing rows with a random objective, at one racer and at four.
//!
//! That the probe keeps bounds at all is the unit test
//! `the_cutoff_probe_publishes_the_bounds_its_probes_fix` in the driver: on these models the
//! bounds come from the four-racer searches only, and how many depends on when the probe and the
//! incumbent land, so a count here is not repeatable.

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

/// A random binary model over `n` columns: `m` knapsack rows with weights 1 to 9 and a capacity
/// of about half their total, and an objective of 1 to 20 maximised.
fn knapsacks(rng: &mut Lcg, n: usize, m: usize) -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let v: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), rng.int(1, 20) as f64, 0.0, 1.0))
        .collect();
    for i in 0..m {
        let t: Vec<_> = v.iter().map(|&c| (c, rng.int(1, 9) as f64)).collect();
        let total: f64 = t.iter().map(|e| e.1).sum();
        b.add_constraint(
            format!("k{i}"),
            &t,
            f64::NEG_INFINITY,
            (total / 2.0).floor(),
        );
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// The best objective over every binary point satisfying the rows.
fn enumerated_optimum(lp: &Model) -> f64 {
    let n = lp.num_cols();
    let mut best = f64::NEG_INFINITY;
    for p in 0..1u32 << n {
        let x: Vec<f64> = (0..n).map(|j| f64::from((p >> j) & 1)).collect();
        let mut act = vec![0.0; lp.num_rows()];
        for (j, &xj) in x.iter().enumerate() {
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                act[lp.row_idx[k]] += lp.val[k] * xj;
            }
        }
        if act
            .iter()
            .enumerate()
            .all(|(i, &a)| a <= lp.row_upper[i] + 1e-9)
        {
            best = best.max(lp.obj.iter().zip(&x).map(|(c, v)| c * v).sum());
        }
    }
    best
}

/// Arm 1.
#[test]
fn the_search_with_the_cutoff_fixings_proves_the_enumerated_optimum() {
    let mut rng = Lcg(3508);
    let mut kept = 0u64;
    for model in 0..60 {
        let n = rng.int(8, 14) as usize;
        let m = rng.int(1, 3) as usize;
        let lp = knapsacks(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for racers in [1, 4] {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(racers),
                    probing_cutoff_fixings: true,
                    ..mip::Options::default()
                },
            );
            let what = format!("model {model}, {racers} racers");
            assert_eq!(got.status, mip::Status::Optimal, "{what}");
            assert!(
                (got.objective - want).abs() <= 1e-6 * want.abs().max(1.0),
                "{what}: {} against the enumerated {want}",
                got.objective
            );
            kept += got.cutoff_fixings;
        }
    }
    // Reported, not asserted: see the module docs.
    eprintln!("{kept} bounds kept from cutoff probes");
}
