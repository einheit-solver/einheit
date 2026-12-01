//! GMI cuts from other optimal vertices of the root relaxation ([`mip::Options::gmi_bases`]): the
//! correctness gate.
//!
//! 1. **The search proves the enumerated optimum with it on**, on random binary models of
//!    knapsack rows with a random objective, at one racer and at four.
//! 2. **The search with it reports the optimum the search without it reports** on small
//!    single-item lot-sizing models with free inventory, whose root has a degenerate optimal face.
//! 3. **It fires**: the root loops keep cuts from other optimal vertices.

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

/// A single-item lot-sizing model over `periods`: production `x_t ≤ cap·y_t` at a unit cost, a
/// setup `y_t` at a fixed cost, free inventory `s_t`, and a demand each period.
fn lot_sizing(rng: &mut Lcg, periods: usize) -> Model {
    let mut b = ModelBuilder::new();
    let cap = 4500.0;
    let mut prev = None;
    let mut ys = Vec::new();
    for t in 0..periods {
        let x = b.add_var(
            format!("x{t}"),
            rng.int(292, 312) as f64 / 100.0,
            0.0,
            f64::INFINITY,
        );
        let s = b.add_var(format!("s{t}"), 0.0, 0.0, f64::INFINITY);
        let y = b.add_var(format!("y{t}"), 250.0, 0.0, 1.0);
        ys.push(y);
        let d = [318.5, 402.5, 861.0][rng.int(0, 2) as usize];
        let mut bal = vec![(x, 1.0), (s, -1.0)];
        if let Some(p) = prev {
            bal.push((p, 1.0));
        }
        b.add_constraint(format!("bal{t}"), &bal, d, d);
        b.add_constraint(
            format!("vub{t}"),
            &[(x, 1.0), (y, -cap)],
            f64::NEG_INFINITY,
            0.0,
        );
        prev = Some(s);
    }
    let mut lp = b.build().unwrap();
    for y in ys {
        lp.col_type[y.index()] = VarType::Binary;
    }
    lp
}

fn with_bases(racers: usize, bases: u32) -> mip::Options {
    mip::Options {
        workers: Some(racers),
        gmi_bases: bases,
        ..mip::Options::default()
    }
}

/// Arms 1 and 3 on knapsacks.
#[test]
fn the_search_with_gmi_from_other_vertices_proves_the_enumerated_optimum() {
    let mut rng = Lcg(3765);
    let mut kept = 0u64;
    for model in 0..60 {
        let n = rng.int(8, 14) as usize;
        let m = rng.int(1, 3) as usize;
        let lp = knapsacks(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for racers in [1, 4] {
            let got = mip::solve(&lp, &with_bases(racers, 4));
            let what = format!("model {model}, {racers} racers");
            assert_eq!(got.status, mip::Status::Optimal, "{what}");
            assert!(
                (got.objective - want).abs() <= 1e-6 * want.abs().max(1.0),
                "{what}: {} against the enumerated {want}",
                got.objective
            );
            kept += got.root_gmi_base_cuts;
        }
    }
    eprintln!("{kept} GMI cuts kept from other optimal vertices on the knapsacks");
}

/// Arms 2 and 3 on lot-sizing.
#[test]
fn the_search_with_gmi_from_other_vertices_reports_the_same_lot_sizing_optimum() {
    let mut rng = Lcg(29366);
    let mut kept = 0u64;
    for model in 0..12 {
        let periods = rng.int(6, 10) as usize;
        let lp = lot_sizing(&mut rng, periods);
        let off = mip::solve(&lp, &with_bases(1, 0));
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        for racers in [1, 4] {
            let on = mip::solve(&lp, &with_bases(racers, 4));
            let what = format!("model {model}, {racers} racers");
            assert_eq!(on.status, mip::Status::Optimal, "{what}");
            assert!(
                (on.objective - off.objective).abs() <= 1e-6 * off.objective.abs().max(1.0),
                "{what}: {} against {}",
                on.objective,
                off.objective
            );
            kept += on.root_gmi_base_cuts;
        }
    }
    eprintln!("{kept} GMI cuts kept from other optimal vertices on the lot-sizing models");
    assert!(
        kept > 0,
        "no root loop kept a cut from another optimal vertex"
    );
}
