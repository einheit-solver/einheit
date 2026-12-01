//! The closed-root loop (`closed_root_loop`): a root cut loop that left the bound where the root
//! LP had it runs again with clique and zero-half cuts, and its relaxation replaces the shipped
//! one when it moved the bound.
//!
//! Arms:
//! * on a clique of five binaries written as its ten edges, with only c-MIR of the shipped families, the shipped loop finds
//!   nothing; the closed-root loop's clique cut moves the bound, is adopted, and the search proves
//!   the same optimum as without it.
//! * under the capped trigger (`closed_root_trigger`), random conflict models prove the optimum
//!   the search without the closed-root loop proves, at one racer and at four; on some of them
//!   the shipped loop moves the bound and stalls, the closed loop's first round takes its full
//!   cap, and the loop is adopted where the first-round trigger keeps it out.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// max x0 + x1 + x2 + x3 + x4 over the ten pairwise conflicts of five binaries, a clique written
/// as its edges: the LP sets every column to ½ (bound 2.5), the clique
/// cut Σ x ≤ 1 closes it at 1.
fn five_clique() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x: Vec<_> = (0..5)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, 1.0))
        .collect();
    for i in 0..5 {
        for j in i + 1..5 {
            b.add_constraint(
                format!("e{i}{j}"),
                &[(x[i], 1.0), (x[j], 1.0)],
                f64::NEG_INFINITY,
                1.0,
            );
        }
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 5];
    lp
}

fn opts(closed_root_loop: bool, shipped_cuts: bool) -> mip::Options {
    mip::Options {
        // One racer, no presolve and no probing: the root is the model as given.
        workers: Some(1),
        presolve: false,
        probing_race: false,
        // Symmetry handling off: the five columns of the clique are interchangeable, and its
        // fixings close the root LP at the optimum before either loop runs.
        symmetry: false,
        // Only c-MIR of the shipped families: it finds nothing on these two-column rows, so the
        // shipped loop leaves the bound where the root LP has it. With no shipped separator at
        // all the closed-root loop does not run.
        cmir_cuts: true,
        gmi_cuts: shipped_cuts,
        aggregation_cuts: shipped_cuts,
        closed_root_loop,
        ..mip::Options::default()
    }
}

#[test]
fn a_stalled_root_adopts_the_closed_loop_and_keeps_the_optimum() {
    let lp = five_clique();
    let off = mip::solve(&lp, &opts(false, false));
    let on = mip::solve(&lp, &opts(true, false));
    assert_eq!(off.status, mip::Status::Optimal);
    assert_eq!(on.status, mip::Status::Optimal);
    assert!((off.objective - 1.0).abs() < 1e-9 && (on.objective - 1.0).abs() < 1e-9);
    assert!(
        (off.root_cut_bound - off.root_lp_bound).abs() < 1e-9,
        "the shipped loop must find nothing here: {} vs {}",
        off.root_cut_bound,
        off.root_lp_bound
    );
    assert!(on.closed_root_loop, "the closed-root loop was adopted");
    assert!(
        on.root_cut_bound < on.root_lp_bound - 1e-6,
        "its clique cut moved the bound: {} vs {}",
        on.root_cut_bound,
        on.root_lp_bound
    );
    assert!(!off.closed_root_loop);
}

/// Tiny deterministic LCG, so the battery is reproducible bit for bit.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

/// A weighted stable-set model on `n` binaries written as its conflict edges, each pair in
/// conflict with probability `density` in 100: the LP is degenerate at one half, and its cliques
/// and odd cycles are what the closed-root loop's families cut.
fn conflicts(seed: u64, n: usize, density: u64) -> Model {
    let mut rng = Lcg(seed);
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x: Vec<_> = (0..n)
        .map(|i| b.add_var(format!("x{i}"), 1.0 + (rng.next() % 5) as f64, 0.0, 1.0))
        .collect();
    for i in 0..n {
        for j in i + 1..n {
            if rng.next() % 100 < density {
                b.add_constraint(
                    format!("e{i}_{j}"),
                    &[(x[i], 1.0), (x[j], 1.0)],
                    f64::NEG_INFINITY,
                    1.0,
                );
            }
        }
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// The closed-root loop under `trigger`, with rounds of at most three cuts.
fn capped_opts(racers: usize, trigger: mip::ClosedRootTrigger) -> mip::Options {
    let mut o = mip::Options {
        workers: Some(racers),
        closed_root_trigger: trigger,
        // Three cuts a round: on models this small a round of clique and zero-half cuts fills
        // that, so the capped trigger's first closed round has a cap to reach.
        root_cut_per_round: 3,
        ..mip::Options::default()
    };
    // A tail-off of a twentieth of the bound, so the shipped loop stalls after a round or two
    // that moved the bound.
    o.root_cut_stops.tailoff = 0.05;
    o
}

#[test]
fn the_capped_trigger_keeps_the_optimum_and_lets_the_closed_loop_in() {
    use mip::ClosedRootTrigger::{Capped, FirstRound};
    let mut let_in = 0u32;
    for seed in 0..24u64 {
        let lp = conflicts(
            0xc105ed + seed,
            22 + (seed % 4) as usize * 3,
            18 + seed % 3 * 6,
        );
        let base = mip::solve(
            &lp,
            &mip::Options {
                workers: Some(1),
                closed_root_loop: false,
                ..mip::Options::default()
            },
        );
        assert_eq!(base.status, mip::Status::Optimal, "model {seed}");
        let first = mip::solve(&lp, &capped_opts(1, FirstRound));
        for racers in [1, 4] {
            let on = mip::solve(&lp, &capped_opts(racers, Capped));
            assert_eq!(
                on.status,
                mip::Status::Optimal,
                "model {seed}, {racers} racers"
            );
            assert!(
                (on.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
                "model {seed}, {racers} racers: {} against {}",
                on.objective,
                base.objective
            );
            // Adopted under the capped trigger where the first-round trigger keeps the loop out:
            // the shipped loop moved the bound, stalled, and the closed round took its cap.
            if racers == 1 && on.closed_root_loop && !first.closed_root_loop {
                let_in += 1;
            }
        }
    }
    assert!(
        let_in >= 3,
        "the capped trigger let the closed loop in on only {let_in} models"
    );
}
