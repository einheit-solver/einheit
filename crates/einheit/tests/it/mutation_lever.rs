//! The mutation neighbourhood's lever gate ([`mip::Options::mutation`]): the search with it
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

/// A 0/1 knapsack of `n` items over two capacity rows, values near the weights: a tree with
/// many incumbents.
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

fn solve(lp: &Model, mutation: bool) -> mip::Solution {
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(2),
            heuristic_queue: true,
            // No feasibility jump: its point is no centre for a neighbourhood
            // (`Racer::rins_centre`), and on these knapsacks it finds the first incumbents.
            feasibility_jump: false,
            mutation,
            node_limit: Some(200_000),
            ..mip::Options::default()
        },
    )
}

/// Same optimum with the mutation on as off on twenty 90-item two-row knapsacks.
#[test]
fn the_search_with_mutation_keeps_the_optimum() {
    let mut rng = Lcg(7007);
    let mut runs = 0;
    for model in 0..20 {
        let lp = knapsack(&mut rng, 90);
        let off = solve(&lp, false);
        let on = solve(&lp, true);
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        assert_eq!(on.status, mip::Status::Optimal, "model {model}");
        assert!(
            (on.objective - off.objective).abs() <= 1e-6 * off.objective.abs().max(1.0),
            "model {model}: {} with mutation, {} without",
            on.objective,
            off.objective
        );
        assert_eq!(off.mutation_runs, 0, "model {model}: off runs none");
        runs += on.mutation_runs;
    }
    // These trees are small: their heuristic jobs run before the first incumbent or find a
    // better point themselves, so the count is reported, not asserted. The driver's
    // `mutation_on_the_worker_improves_the_incumbent` pins that the neighbourhood runs and
    // installs.
    eprintln!("{runs} mutation sub-MIPs");
}

fn solve_widening(lp: &Model) -> mip::Solution {
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(2),
            heuristic_queue: true,
            feasibility_jump: false,
            mutation: true,
            mutation_carried: true,
            mutation_adaptive: true,
            mutation_root_stalls: 10,
            node_limit: Some(200_000),
            ..mip::Options::default()
        },
    )
}

/// Same optimum with the mutation that widens its neighbourhood and runs its sub-MIP's root loop
/// through its stalls ([`mip::Options::mutation_adaptive`], [`mip::Options::mutation_root_stalls`],
/// with [`mip::Options::mutation_carried`]) as with the mutation off, on the same knapsacks.
#[test]
fn the_search_with_the_widening_mutation_keeps_the_optimum() {
    let mut rng = Lcg(7007);
    let mut runs = 0;
    for model in 0..20 {
        let lp = knapsack(&mut rng, 90);
        let off = solve(&lp, false);
        let on = solve_widening(&lp);
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        assert_eq!(on.status, mip::Status::Optimal, "model {model}");
        assert!(
            (on.objective - off.objective).abs() <= 1e-6 * off.objective.abs().max(1.0),
            "model {model}: {} with the widening mutation, {} without",
            on.objective,
            off.objective
        );
        runs += on.mutation_runs;
    }
    // As above, the count is reported: the driver's
    // `an_empty_mutation_neighbourhood_widens_the_next` pins that the share moves.
    eprintln!("{runs} mutation sub-MIPs");
}

/// The root mutation ([`mip::Options::mutation_root`]): the root's heuristics job mutates the
/// incumbent, so more mutation runs happen than with the node jobs' own rule alone, and the
/// optimum is the one the search without it proves.
#[test]
fn the_root_mutation_runs_and_keeps_the_optimum() {
    let run = |lp: &Model, root: bool| {
        mip::solve(
            lp,
            &mip::Options {
                // One racer: the runs are counted run to run.
                workers: Some(1),
                heuristic_queue: true,
                // As in `solve`: feasibility jump's point is no centre for a neighbourhood.
                feasibility_jump: false,
                mutation: true,
                mutation_root: root,
                node_limit: Some(200_000),
                ..mip::Options::default()
            },
        )
    };
    let mut rng = Lcg(9119);
    let (mut with_root, mut without) = (0, 0);
    for model in 0..10 {
        let lp = knapsack(&mut rng, 90);
        let base = run(&lp, false);
        let on = run(&lp, true);
        assert_eq!(on.status, mip::Status::Optimal, "model {model}");
        assert!(
            (on.objective - base.objective).abs() <= 1e-6 * base.objective.abs().max(1.0),
            "model {model}: {} with the root mutation, {} without",
            on.objective,
            base.objective
        );
        with_root += on.mutation_runs;
        without += base.mutation_runs;
    }
    assert!(
        with_root > without,
        "the root mutation added no run: {with_root} with it, {without} without"
    );
}
