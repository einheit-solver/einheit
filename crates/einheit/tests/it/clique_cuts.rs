//! Clique cuts over the clique table ([`mip::Options::clique_cuts`]) and zero-half cuts
//! ([`mip::Options::zero_half_cuts`]): the correctness gate.
//!
//! 1. **A merged clique closes a root gap the rows leave.** Maximise `a + b + c` over binaries
//!    with `a + b ≤ 1`, `b + c ≤ 1`, `a + c ≤ 1`: the LP takes all three at ½ for 1.5, the optimum
//!    is 1. The table merges the three rows into `a + b + c ≤ 1`, and the loop with only the
//!    clique family takes the root bound to 1; without the table it stays at 1.5.
//! 2. **The search proves the enumerated optimum with both families on**, on random binary
//!    models made of what a clique table reads — set-packing and set-partitioning rows, pairs,
//!    implications, knapsack sides — at one racer and at three, with presolve on and off, with
//!    probing before the search and racing the root (each gives the clique table its conflicts),
//!    and with restarts on any probe fixing, whose restarted search takes the conflicts carried
//!    through its presolve.
//! 3. **The families fire** on those models: the gate is not vacuous.

#![cfg(feature = "mip")]

use einheit::lp::{Driver, Model, Options, PresolveMode, Sense, VarType, solve};
use einheit::mip;
use einheit::mip::clique::CliqueTable;
use einheit::mip::cuts::{RootCutParams, root_cut_loop};
use einheit::model::ModelBuilder;

fn triangle() -> Model {
    let mut b = ModelBuilder::new();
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
    lp.sense = Sense::Maximize;
    lp.col_type = vec![VarType::Binary; 3];
    lp
}

fn lp_opts() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

/// Arm 1: the loop with only the clique family closes the root gap; without a table nothing
/// does.
#[test]
fn the_merged_clique_closes_the_root_gap() {
    let lp = triangle();
    let table = CliqueTable::new(&lp);
    assert_eq!(table.len(), 1, "the three rows merge into one clique");
    let root = solve(&lp, &lp_opts());
    assert!((root.objective - 1.5).abs() < 1e-9, "{}", root.objective);
    let only = |cliques| RootCutParams {
        cmir: false,
        gmi: false,
        aggregation: false,
        cliques,
        ..RootCutParams::default()
    };
    let on = root_cut_loop(&lp, &root, &lp_opts(), &only(Some(&table)), None, 0.0);
    assert!((on.bound_after - 1.0).abs() < 1e-6, "{}", on.bound_after);
    assert_eq!(on.pool_clique, 1);
    let off = root_cut_loop(&lp, &root, &lp_opts(), &only(None), None, 0.0);
    assert!((off.bound_after - 1.5).abs() < 1e-9, "{}", off.bound_after);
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

/// A random binary model over `n` columns and `m` rows of the kinds a clique table reads, with a
/// random objective maximised: the LP relaxation spreads value over packing rows, where cliques
/// spanning rows cut it off.
fn packing_mip(rng: &mut Lcg, n: usize, m: usize) -> Model {
    let inf = f64::INFINITY;
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let v: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), rng.int(-2, 9) as f64, 0.0, 1.0))
        .collect();
    for i in 0..m {
        let (terms, lo, hi): (Vec<(usize, f64)>, f64, f64) = match rng.int(0, 5) {
            0 | 1 => {
                let k = rng.int(2, 3) as usize;
                let t = rng.pick(n, k).into_iter().map(|j| (j, 1.0)).collect();
                (t, -inf, 1.0)
            }
            2 => {
                let k = rng.int(2, 4) as usize;
                let t = rng.pick(n, k).into_iter().map(|j| (j, 1.0)).collect();
                (t, 1.0, 1.0)
            }
            3 => {
                let c = rng.pick(n, 2);
                (vec![(c[0], 1.0), (c[1], -1.0)], -inf, 0.0)
            }
            4 => {
                let k = rng.int(3, 5) as usize;
                let t: Vec<(usize, f64)> = rng
                    .pick(n, k)
                    .into_iter()
                    .map(|j| (j, rng.int(1, 6) as f64))
                    .collect();
                let total: f64 = t.iter().map(|e| e.1).sum();
                (t, -inf, (total / 2.0).floor())
            }
            _ => {
                let c = rng.pick(n, 3);
                (
                    vec![(c[0], 1.0), (c[1], 1.0), (c[2], -1.0)],
                    -inf,
                    rng.int(0, 1) as f64,
                )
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

fn run(
    lp: &Model,
    racers: usize,
    presolve: bool,
    probing: bool,
    probe_share: f64,
) -> mip::Solution {
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(racers),
            presolve,
            // With probing, its conflicts join the clique table; without it, probing races the
            // root (the default) and the table takes the racing probe's conflicts once published.
            probing,
            // A small share restarts the search on any probe fixing, and the restarted search's
            // table takes the conflicts carried through its presolve.
            probing_restart_min_fixed_share: probe_share,
            clique_cuts: true,
            zero_half_cuts: true,
            // Far above any model here: a cut that removes the optimum makes the search report a
            // worse one, and a runaway search becomes a failed status instead of a hung test.
            node_limit: Some(50_000),
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap()),
    )
}

/// Arms 2 and 3: the enumerated optimum (or infeasibility) on 300 random packing models, at one
/// racer and three, presolve on and off, with clique and zero-half cuts on; and both families
/// put cuts in the pool somewhere.
#[test]
fn the_search_with_clique_and_zero_half_cuts_proves_the_enumerated_optimum() {
    let mut rng = Lcg(2830);
    let (mut clique_cuts, mut zero_half_cuts, mut merged, mut conflicts) =
        (0u64, 0u64, 0usize, 0usize);
    let mut restarts = 0u64;
    for model in 0..300 {
        let n = rng.int(5, 10) as usize;
        let m = rng.int(4, 10) as usize;
        let lp = packing_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        let restarting = 1e-9;
        let default = mip::Options::default().probing_restart_min_fixed_share;
        for (racers, presolve, probing, share) in [
            (1, false, false, default),
            (1, true, true, default),
            (3, false, true, default),
            (3, true, false, default),
            (3, true, false, restarting),
            (3, false, false, restarting),
        ] {
            let got = run(&lp, racers, presolve, probing, share);
            let what = format!(
                "model {model}, {racers} racers, presolve {presolve}, probing {probing}, \
                 restart share {share}"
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
            clique_cuts += got.root_cuts_clique;
            zero_half_cuts += got.root_cuts_zerohalf;
            merged += got.clique_table.extended;
            restarts += u64::from(got.restarts);
            conflicts += got.clique_table.conflicts;
        }
    }
    assert!(clique_cuts > 0, "no clique cut was pooled");
    assert!(zero_half_cuts > 0, "no zero-half cut was pooled");
    assert!(merged > 0, "no clique was merged");
    assert!(conflicts > 0, "probing gave the table no conflict");
    assert!(restarts > 0, "no search restarted with conflicts to carry");
    eprintln!(
        "{clique_cuts} clique cuts, {zero_half_cuts} zero-half cuts, {merged} merged, \
         {conflicts} conflicts from probing"
    );
}
