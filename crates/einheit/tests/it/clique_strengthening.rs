//! Clique strengthening before the root LP ([`mip::Options::clique_strengthening`]): the
//! correctness gate.
//!
//! 1. **An extended row closes the root gap the rows leave.** Maximise `a + b + c` over binaries
//!    with `a + b ≤ 1`, `b + c ≤ 1`, `a + c ≤ 1`: the LP relaxation takes all three at ½ for
//!    1.5. With the rows rewritten to `a + b + c ≤ 1` it solves at the optimum 1.
//! 2. **The search proves the enumerated optimum with it on**, on random binary models of
//!    set-packing, set-partitioning, implication and knapsack rows, at one racer and at four,
//!    with presolve on and off.
//! 3. **It fires** on those models: rows are extended, rows are dropped and columns are fixed, so
//!    the gate is not vacuous.

#![cfg(feature = "mip")]

use einheit::lp::{Driver, Model, Options, PresolveMode, Sense, VarType, solve};
use einheit::mip;
use einheit::mip::clique::{CliqueTable, strengthen};
use einheit::model::ModelBuilder;

fn triangle() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let v: Vec<_> = ["a", "b", "c"]
        .iter()
        .map(|n| b.add_var(*n, 1.0, 0.0, 1.0))
        .collect();
    for (i, j) in [(0, 1), (1, 2), (0, 2)] {
        b.add_constraint(
            format!("r{i}{j}"),
            &[(v[i], 1.0), (v[j], 1.0)],
            f64::NEG_INFINITY,
            1.0,
        );
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 3];
    lp
}

/// Arm 1: the triangle's LP relaxation sits at 1.5; rewritten, one row is extended, two are
/// dropped, and its relaxation is the optimum 1. The search with the rewrite on reports the same
/// counts.
#[test]
fn the_extended_row_closes_the_root_gap() {
    let lp = triangle();
    let relax = |m: &Model| {
        solve(
            m,
            &Options {
                driver: Driver::Dual,
                presolve: PresolveMode::Off,
                ..Options::default()
            },
        )
        .objective
    };
    assert!((relax(&lp) - 1.5).abs() < 1e-9, "{}", relax(&lp));
    let (out, done) = strengthen(&lp, &CliqueTable::new(&lp)).expect("the triangle strengthens");
    assert_eq!((done.rows_extended, done.rows_dropped), (1, 2));
    assert!((relax(&out) - 1.0).abs() < 1e-9, "{}", relax(&out));
    let on = mip::solve(
        &lp,
        &mip::Options {
            clique_strengthening: true,
            // Presolve off: it would hand the rewrite a model other than the triangle.
            presolve: false,
            ..mip::Options::default()
        },
    );
    assert_eq!(on.status, mip::Status::Optimal);
    assert!((on.objective - 1.0).abs() < 1e-9, "{}", on.objective);
    assert_eq!((on.clique_rows_extended, on.clique_rows_dropped), (1, 2));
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

    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }

    /// `k` distinct columns of `n`.
    fn pick(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut cols: Vec<usize> = Vec::with_capacity(k);
        while cols.len() < k.min(n) {
            let j = self.int(0, n as i64 - 1) as usize;
            if !cols.contains(&j) {
                cols.push(j);
            }
        }
        cols
    }
}

/// A random binary model over `n` columns and `m` rows, mostly pairs and triples of packing rows
/// so that cliques spanning rows are common, with partitions, implications, packing rows written
/// on their lower side, and knapsack rows beside them, and a random objective maximised.
fn packing_mip(rng: &mut Lcg, n: usize, m: usize) -> Model {
    let inf = f64::INFINITY;
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let v: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), rng.int(-2, 9) as f64, 0.0, 1.0))
        .collect();
    for i in 0..m {
        let (terms, lo, hi): (Vec<(usize, f64)>, f64, f64) = match rng.int(0, 6) {
            0..=2 => {
                let k = rng.int(2, 3) as usize;
                let t = rng.pick(n, k).into_iter().map(|j| (j, 1.0)).collect();
                (t, -inf, 1.0)
            }
            3 => {
                let k = rng.int(2, 3) as usize;
                let t = rng.pick(n, k).into_iter().map(|j| (j, 1.0)).collect();
                (t, 1.0, 1.0)
            }
            4 => {
                let c = rng.pick(n, 2);
                (vec![(c[0], 1.0), (c[1], -1.0)], -inf, 0.0)
            }
            5 => {
                let k = rng.int(2, 3) as usize;
                let t = rng.pick(n, k).into_iter().map(|j| (j, -2.0)).collect();
                (t, -2.0, inf)
            }
            _ => {
                let k = rng.int(3, 5) as usize;
                let t: Vec<(usize, f64)> = rng
                    .pick(n, k)
                    .into_iter()
                    .map(|j| (j, rng.int(1, 6) as f64))
                    .collect();
                let total: f64 = t.iter().map(|e| e.1).sum();
                (t, -inf, (total / 2.0).floor())
            }
        };
        let t: Vec<_> = terms.iter().map(|&(j, a)| (v[j], a)).collect();
        b.add_constraint(format!("r{i}"), &t, lo, hi);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// The best objective over every binary point satisfying the rows, or `None`.
fn enumerated_optimum(lp: &Model) -> Option<f64> {
    let n = lp.num_cols();
    let mut best: Option<f64> = None;
    for p in 0..1u32 << n {
        let x: Vec<f64> = (0..n).map(|j| f64::from((p >> j) & 1)).collect();
        let mut act = vec![0.0; lp.num_rows()];
        for (j, &xj) in x.iter().enumerate() {
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                act[lp.row_idx[k]] += lp.val[k] * xj;
            }
        }
        let ok = act
            .iter()
            .enumerate()
            .all(|(i, &a)| a >= lp.row_lower[i] - 1e-9 && a <= lp.row_upper[i] + 1e-9);
        if ok {
            let z: f64 = lp.obj.iter().zip(&x).map(|(c, v)| c * v).sum();
            best = Some(best.map_or(z, |b: f64| b.max(z)));
        }
    }
    best
}

/// Arms 2 and 3: the enumerated optimum (or infeasibility) on 300 random packing models, at one
/// racer and four, presolve on and off; and the rewrite extends, drops and fixes somewhere.
#[test]
fn the_search_with_clique_strengthening_proves_the_enumerated_optimum() {
    let mut rng = Lcg(3746);
    let (mut extended, mut dropped, mut fixed) = (0u64, 0u64, 0u64);
    for model in 0..300 {
        let n = rng.int(5, 10) as usize;
        let m = rng.int(4, 12) as usize;
        let lp = packing_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for (racers, presolve) in [(1, false), (1, true), (4, false), (4, true)] {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(racers),
                    presolve,
                    clique_strengthening: true,
                    // Far above any model here: a rewrite that removes the optimum makes the
                    // search report a worse one, and a runaway search a failed status instead of
                    // a hung test.
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                },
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
            extended += got.clique_rows_extended;
            dropped += got.clique_rows_dropped;
            fixed += got.clique_fixed;
        }
    }
    assert!(extended > 0, "no row was extended");
    assert!(dropped > 0, "no row was dropped");
    assert!(fixed > 0, "no column was fixed");
    eprintln!("{extended} extended, {dropped} dropped, {fixed} fixed");
}

/// The `moved` mode ([`mip::Options::clique_strengthening_moved`]): the same enumerated optimum
/// on the same random packing models, and the rewrite is both kept and dropped somewhere.
#[test]
fn the_search_with_the_rewrite_kept_only_where_it_moves_the_root_proves_the_enumerated_optimum() {
    let mut rng = Lcg(3762);
    let (mut fired, mut reverted) = (0u64, 0u64);
    for model in 0..300 {
        let n = rng.int(5, 10) as usize;
        let m = rng.int(4, 12) as usize;
        let lp = packing_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for racers in [1, 4] {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(racers),
                    // Presolve off, so the rewrite sees the rows as drawn and fires often.
                    presolve: false,
                    clique_strengthening: true,
                    clique_strengthening_moved: true,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                },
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
            if got.clique_rows_extended + got.clique_rows_dropped + got.clique_fixed > 0 {
                fired += 1;
                reverted += u64::from(got.clique_reverted);
            }
        }
    }
    eprintln!("{fired} solves fired the rewrite, {reverted} dropped it");
    assert!(reverted > 0, "no rewrite was dropped");
    assert!(fired > reverted, "every rewrite was dropped");
}
