//! Conflict analysis (`Options::conflict_analysis`): node LPs that are infeasible or reach the
//! cutoff leave rows the search learns and propagates at every node.
//!
//! Arms:
//! * same optimum: on a roster of small equality knapsacks and multi-dimensional knapsacks, some
//!   of them infeasible, the search with conflict analysis reports the carry's status and
//!   objective, at one racer and at four;
//! * non-vacuity: over the roster it learns rows of both kinds and clauses, and the rows prune or
//!   tighten at nodes, and with it off every count is zero.
//! * shortening (`Options::conflict_shorten`): on knapsacks over more columns than a learned row
//!   may have, the search keeps the carry's answer, and learns rows where conflict analysis
//!   without it refuses nearly every one.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// A small deterministic generator, so the roster is the same on every run.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % below
    }
}

/// `rows` equality rows `Σ aᵢⱼxⱼ = bᵢ` over `n` binaries, `bᵢ` half the row's sum (some have no
/// integer point: the market-split shape, whose node LPs are mostly infeasible), minimising a
/// random cost.
fn equality_knapsack(seed: u64, n: usize, rows: usize) -> Model {
    let mut g = Lcg(seed);
    let mut b = ModelBuilder::new();
    let x: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), (g.next(20) + 1) as f64, 0.0, 1.0))
        .collect();
    for i in 0..rows {
        let a: Vec<f64> = (0..n).map(|_| (g.next(30) + 1) as f64).collect();
        let rhs = (a.iter().sum::<f64>() / 2.0).floor();
        let row: Vec<_> = x.iter().zip(&a).map(|(&v, &c)| (v, c)).collect();
        b.add_constraint(format!("r{i}"), &row, rhs, rhs);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// A maximising multi-dimensional knapsack over `n` binaries with `rows` capacity rows at half
/// the row's weight: its node LPs mostly end at the cutoff.
fn multi_knapsack(seed: u64, n: usize, rows: usize) -> Model {
    let mut g = Lcg(seed);
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), (g.next(40) + 10) as f64, 0.0, 1.0))
        .collect();
    for i in 0..rows {
        let a: Vec<f64> = (0..n).map(|_| (g.next(40) + 5) as f64).collect();
        let cap = (a.iter().sum::<f64>() / 2.0).floor();
        let row: Vec<_> = x.iter().zip(&a).map(|(&v, &c)| (v, c)).collect();
        b.add_constraint(format!("cap{i}"), &row, f64::NEG_INFINITY, cap);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

fn roster() -> Vec<(String, Model)> {
    let mut all = Vec::new();
    for seed in 1..=6 {
        all.push((format!("eq-{seed}"), equality_knapsack(seed, 14, 2)));
        all.push((format!("mkp-{seed}"), multi_knapsack(seed, 24, 3)));
    }
    all
}

/// No cuts and no heuristics beyond the defaults' own, so the tree does the work and its node
/// LPs end infeasible or at the cutoff often.
fn opts(racers: usize, conflict_analysis: bool) -> mip::Options {
    mip::Options {
        workers: Some(racers),
        conflict_analysis,
        root_cuts: false,
        mip_gap: 0.0,
        ..mip::Options::default()
    }
}

#[test]
fn conflict_analysis_keeps_the_carrys_answer() {
    for racers in [1, 4] {
        for (name, lp) in roster() {
            let carry = mip::solve(&lp, &opts(racers, false));
            let sol = mip::solve(&lp, &opts(racers, true));
            assert_eq!(sol.status, carry.status, "{name}, {racers} racers");
            if carry.status == mip::Status::Optimal {
                assert!(
                    (sol.objective - carry.objective).abs() <= 1e-6,
                    "{name}, {racers} racers: {} vs the carry's {}",
                    sol.objective,
                    carry.objective
                );
            }
        }
    }
}

#[test]
fn conflict_analysis_learns_rows_and_uses_them() {
    let mut on = mip::conflict::ConflictReport::default();
    let mut off = mip::conflict::ConflictReport::default();
    for (_, lp) in roster() {
        // One racer: the counts are those of one search path.
        on.add(&mip::solve(&lp, &opts(1, true)).conflict);
        off.add(&mip::solve(&lp, &opts(1, false)).conflict);
    }
    assert_eq!(
        off,
        mip::conflict::ConflictReport::default(),
        "off learns nothing"
    );
    assert!(
        on.learned_infeasible > 0,
        "no row from an infeasible node LP: {on:?}"
    );
    assert!(
        on.learned_cutoff > 0,
        "no row from a node LP at the cutoff: {on:?}"
    );
    assert!(
        on.learned_clauses > 0,
        "no proof resolved to a clause: {on:?}"
    );
    assert!(
        on.prunes + on.tightenings > 0,
        "the learned rows never acted at a node: {on:?}"
    );
}

/// Multi-dimensional knapsacks over 36 binaries: a dual proof there runs over every column, more
/// than the 30 a learned row may have.
fn wide_roster() -> Vec<(String, Model)> {
    (1..=4)
        .map(|seed| (format!("mkp36-{seed}"), multi_knapsack(seed, 36, 3)))
        .collect()
}

fn shortening(racers: usize, conflict_shorten: bool) -> mip::Options {
    mip::Options {
        conflict_shorten,
        // No restart: the counts compare one tree with shortening against one without, and a
        // restart replaces the tree that learns with a smaller one.
        restart: false,
        ..opts(racers, true)
    }
}

#[test]
fn shortened_proofs_keep_the_carrys_answer() {
    for racers in [1, 4] {
        for (name, lp) in wide_roster() {
            let carry = mip::solve(&lp, &opts(racers, false));
            let sol = mip::solve(&lp, &shortening(racers, true));
            assert_eq!(sol.status, carry.status, "{name}, {racers} racers");
            if carry.status == mip::Status::Optimal {
                assert!(
                    (sol.objective - carry.objective).abs() <= 1e-6,
                    "{name}, {racers} racers: {} vs the carry's {}",
                    sol.objective,
                    carry.objective
                );
            }
        }
    }
}

#[test]
fn shortening_learns_the_rows_that_were_too_long() {
    let mut with = mip::conflict::ConflictReport::default();
    let mut without = mip::conflict::ConflictReport::default();
    for (_, lp) in wide_roster() {
        with.add(&mip::solve(&lp, &shortening(1, true)).conflict);
        without.add(&mip::solve(&lp, &shortening(1, false)).conflict);
    }
    let learned = |r: &mip::conflict::ConflictReport| r.learned_infeasible + r.learned_cutoff;
    assert!(
        without.refused > 10 * learned(&without).max(1),
        "the whole proofs are not mostly refused here: {without:?}"
    );
    assert!(
        learned(&with) > 10 * learned(&without).max(1),
        "shortening learned no more rows: {with:?} against {without:?}"
    );
    assert!(
        with.prunes + with.tightenings > 0,
        "the shortened rows never acted at a node: {with:?}"
    );
}
