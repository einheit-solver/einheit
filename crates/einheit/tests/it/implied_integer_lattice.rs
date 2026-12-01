//! Implied integers in the objective lattice (`mip::Options::implied_integers`): a model whose
//! objective is integral only through continuous columns that are implied integers is pruned one
//! lattice step below the incumbent, and proves the same optimum as without the option.
//!
//! Arms:
//! * same optimum, option off against on, on makespan models (the objective is one continuous
//!   column above integer loads: the dual argument) and on models whose objective column an
//!   equation defines (the primal argument), at one racer and at three;
//! * the option acts there: it reports the columns and the lattice, the search without it
//!   reports neither, and over the sweep it closes the makespan models in fewer nodes;
//! * a randomized differential over small models built to sit on both sides of every condition
//!   (fractional ratios, sides, bounds and costs, two continuous columns in a row, both senses,
//!   equations, inequalities and ranges): status and optimum agree with the option off, on the
//!   models where the lattice is found and on those where it is refused.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::incumbent;
use einheit::model::ModelBuilder;

/// Tiny deterministic LCG, so every sweep is reproducible bit for bit.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    /// A value in `lo..=hi`.
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
        let span = (hi - lo + 1) as u64;
        #[allow(clippy::cast_possible_wrap)]
        let offset = (self.next() % span) as i64;
        lo + offset
    }
}

/// Jobs of the given lengths on `machines` identical machines, minimise the makespan: `x[j][k]`
/// job `j` on machine `k`, `z ≥` every machine's load. `z` is continuous and free; every row
/// that holds it has integer columns with integral coefficients, so the dual argument marks it.
fn makespan(lengths: &[f64], machines: usize) -> Model {
    let mut b = ModelBuilder::new();
    let x: Vec<Vec<_>> = (0..lengths.len())
        .map(|j| {
            (0..machines)
                .map(|k| b.add_var(format!("x{j}_{k}"), 0.0, 0.0, 1.0))
                .collect()
        })
        .collect();
    let z = b.add_var("z", 1.0, f64::NEG_INFINITY, f64::INFINITY);
    for (j, row) in x.iter().enumerate() {
        let terms: Vec<_> = row.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint(format!("job{j}"), &terms, 1.0, 1.0);
    }
    for k in 0..machines {
        let mut terms: Vec<_> = x
            .iter()
            .zip(lengths)
            .map(|(row, &p)| (row[k], -p))
            .collect();
        terms.push((z, 1.0));
        b.add_constraint(format!("load{k}"), &terms, 0.0, f64::INFINITY);
    }
    let mut lp = b.build().unwrap();
    let mut types = vec![VarType::Binary; lengths.len() * machines];
    types.push(VarType::Continuous);
    lp.col_type = types;
    lp
}

/// Cover a demand at least cost, the cost carried by a continuous column an equation defines:
/// `z = Σ w_k x_k`, `Σ v_k x_k ≥ demand`, minimise `z`. The primal argument marks `z`.
fn cover(weights: &[f64], values: &[f64], demand: f64) -> Model {
    let mut b = ModelBuilder::new();
    let x: Vec<_> = (0..weights.len())
        .map(|k| b.add_var(format!("x{k}"), 0.0, 0.0, 1.0))
        .collect();
    let z = b.add_var("z", 1.0, f64::NEG_INFINITY, f64::INFINITY);
    let mut terms: Vec<_> = x.iter().zip(weights).map(|(&v, &w)| (v, w)).collect();
    terms.push((z, -1.0));
    b.add_constraint("cost", &terms, 0.0, 0.0);
    let terms: Vec<_> = x.iter().zip(values).map(|(&v, &p)| (v, p)).collect();
    b.add_constraint("demand", &terms, demand, f64::INFINITY);
    let mut lp = b.build().unwrap();
    let mut types = vec![VarType::Binary; weights.len()];
    types.push(VarType::Continuous);
    lp.col_type = types;
    lp
}

fn opts(racers: usize, implied_integers: bool) -> mip::Options {
    mip::Options {
        workers: Some(racers),
        implied_integers,
        ..mip::Options::default()
    }
}

/// Both arms prove an optimum, the same one, at a point feasible for the model as given.
fn assert_same_optimum(name: &str, lp: &Model, off: &mip::Solution, on: &mip::Solution) {
    assert_eq!(off.status, mip::Status::Optimal, "{name}: off");
    assert_eq!(on.status, mip::Status::Optimal, "{name}: on");
    assert!(
        (off.objective - on.objective).abs() <= 1e-6 * off.objective.abs().max(1.0),
        "{name}: off {} on {}",
        off.objective,
        on.objective
    );
    for (arm, sol) in [("off", off), ("on", on)] {
        assert!(
            incumbent::verify(lp, &sol.x, 1e-6, 1e-6).is_some(),
            "{name}: {arm}'s point is feasible for the model as given"
        );
    }
}

fn makespan_roster() -> Vec<(String, Model)> {
    let mut rng = Lcg(7);
    (0..12)
        .map(|i| {
            let jobs = 7 + i % 4;
            #[allow(clippy::cast_precision_loss)]
            let lengths: Vec<f64> = (0..jobs).map(|_| rng.range(2, 9) as f64).collect();
            (format!("makespan {i}"), makespan(&lengths, 2 + i % 2))
        })
        .collect()
}

fn cover_roster() -> Vec<(String, Model)> {
    let mut rng = Lcg(11);
    (0..12)
        .map(|i| {
            let n = 8 + i % 5;
            #[allow(clippy::cast_precision_loss)]
            let weights: Vec<f64> = (0..n).map(|_| rng.range(3, 12) as f64).collect();
            #[allow(clippy::cast_precision_loss)]
            let values: Vec<f64> = (0..n).map(|_| rng.range(2, 9) as f64).collect();
            let demand = (values.iter().sum::<f64>() * 0.45).floor() + 0.5;
            (format!("cover {i}"), cover(&weights, &values, demand))
        })
        .collect()
}

#[test]
fn the_lattice_through_implied_integers_keeps_the_optimum() {
    for (name, lp) in makespan_roster().into_iter().chain(cover_roster()) {
        for racers in [1, 3] {
            let off = mip::solve(&lp, &opts(racers, false));
            let on = mip::solve(&lp, &opts(racers, true));
            assert_same_optimum(&format!("{name}, {racers} racers"), &lp, &off, &on);
        }
    }
}

/// The search on the model as given. Presolve substitutes a cost column that sits in one
/// equation out of it, which hands the search an all-integer objective by another route; the
/// arms that read what the detection finds run without it.
fn as_given(implied_integers: bool) -> mip::Options {
    mip::Options {
        presolve: false,
        ..opts(1, implied_integers)
    }
}

#[test]
fn the_option_finds_the_columns_and_the_lattice() {
    for (name, lp) in makespan_roster().into_iter().chain(cover_roster()) {
        let off = mip::solve(&lp, &as_given(false));
        let on = mip::solve(&lp, &as_given(true));
        // Without the option the continuous cost column ends the lattice.
        assert_eq!(
            (off.implied_integers, off.objective_lattice),
            (0, 0.0),
            "{name}"
        );
        assert_eq!(
            (on.implied_integers, on.objective_lattice),
            (1, 1.0),
            "{name}"
        );
        assert_same_optimum(&name, &lp, &off, &on);
    }
}

#[test]
fn the_default_search_reads_the_lattice() {
    // The detection is on by default: a default search, presolve and all, counts the makespan
    // column and prunes on its lattice; turned off, the continuous cost column ends the lattice.
    let defaults = mip::Options::default();
    assert!(defaults.implied_integers);
    assert!(defaults.local_mip);
    for (name, lp) in makespan_roster() {
        let on = mip::solve(&lp, &defaults);
        assert_eq!(
            (on.implied_integers, on.objective_lattice),
            (1, 1.0),
            "{name}"
        );
        let off = mip::solve(&lp, &opts(defaults.crew().unwrap().workers, false));
        assert_eq!(
            (off.implied_integers, off.objective_lattice),
            (0, 0.0),
            "{name}"
        );
        assert_same_optimum(&name, &lp, &off, &on);
    }
}

#[test]
fn presolve_leaves_the_dual_argument_its_columns() {
    // With presolve on, the makespan column is still there for the detection: it sits in a row
    // a machine, none of them an equation.
    for (name, lp) in makespan_roster() {
        let off = mip::solve(&lp, &opts(1, false));
        let on = mip::solve(&lp, &opts(1, true));
        assert_eq!(
            (off.implied_integers, off.objective_lattice),
            (0, 0.0),
            "{name}"
        );
        assert_eq!(
            (on.implied_integers, on.objective_lattice),
            (1, 1.0),
            "{name}"
        );
    }
}

/// One racer and a branching rule without history, so the node counts of the two arms differ by
/// the prune rule alone.
fn counting(implied_integers: bool) -> mip::Options {
    mip::Options {
        // The primal heuristics off: the incumbents then come from the tree in both arms.
        heuristics: Vec::new(),
        pumps: Vec::new(),
        fix_propagate: false,
        ..opts(1, implied_integers)
    }
    .with_brancher(mip::BranchingRule::most_fractional())
}

#[test]
fn the_lattice_closes_makespan_models_in_fewer_nodes() {
    let (mut off_nodes, mut on_nodes) = (0u64, 0u64);
    for (name, lp) in makespan_roster() {
        let off = mip::solve(&lp, &counting(false));
        let on = mip::solve(&lp, &counting(true));
        assert_same_optimum(&name, &lp, &off, &on);
        off_nodes += off.nodes;
        on_nodes += on.nodes;
    }
    assert!(
        on_nodes < off_nodes,
        "the lattice prunes: {on_nodes} nodes with it, {off_nodes} without"
    );
}

/// What a random model was built to be, for the report of the sweep.
#[derive(Default)]
struct Tally {
    models: u32,
    fired: u32,
    optimal: u32,
    fired_optimal: u32,
    infeasible: u32,
    other: u32,
}

/// A small model with one or two continuous cost columns over integer columns. Each choice
/// that a condition of the detection reads is drawn so that both outcomes occur: the continuous
/// column's coefficient (1 or 2, so ratios are integral or not), the sides and bounds (integral
/// or halves), the row kinds, a second continuous column in a row, the costs and the sense.
fn random_model(rng: &mut Lcg) -> Model {
    let mut b = ModelBuilder::new();
    if rng.next().is_multiple_of(2) {
        b.sense(Sense::Maximize);
    }
    let ints = 3 + (rng.next() % 5) as usize;
    let conts = 1 + (rng.next() % 2) as usize;
    let halves = rng.next().is_multiple_of(4);
    let half = |rng: &mut Lcg| {
        if halves && rng.next().is_multiple_of(3) {
            0.5
        } else {
            0.0
        }
    };
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<_> = (0..ints)
        .map(|k| {
            let cost = if rng.next().is_multiple_of(3) {
                rng.range(-3, 3) as f64
            } else {
                0.0
            };
            let upper = if rng.next().is_multiple_of(2) {
                1.0
            } else {
                3.0
            };
            b.add_var(format!("x{k}"), cost, 0.0, upper)
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let z: Vec<_> = (0..conts)
        .map(|k| {
            let cost = rng.range(1, 3) as f64 + half(rng);
            let (lower, upper) = match rng.next() % 3 {
                0 => (f64::NEG_INFINITY, f64::INFINITY),
                1 => (rng.range(-4, 0) as f64 + half(rng), f64::INFINITY),
                _ => (rng.range(-4, 0) as f64, rng.range(6, 20) as f64 + half(rng)),
            };
            b.add_var(format!("z{k}"), cost, lower, upper)
        })
        .collect();
    let rows = 2 + (rng.next() % 4) as usize;
    for i in 0..rows {
        let mut terms = Vec::new();
        #[allow(clippy::cast_precision_loss)]
        for &v in &x {
            if rng.next().is_multiple_of(2) {
                let a = rng.range(-3, 3) as f64;
                if a != 0.0 {
                    terms.push((v, a));
                }
            }
        }
        // The continuous columns: usually one a row, sometimes both.
        let first = (rng.next() % conts as u64) as usize;
        let both = conts == 2 && rng.next().is_multiple_of(5);
        for (k, &v) in z.iter().enumerate() {
            if k == first || both {
                let a = if rng.next().is_multiple_of(4) {
                    2.0
                } else {
                    1.0
                };
                let sign = if rng.next().is_multiple_of(4) {
                    -1.0
                } else {
                    1.0
                };
                terms.push((v, sign * a));
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let side = rng.range(-2, 6) as f64 + half(rng);
        // Mostly rows that bound the cost columns from the side the sense pushes against, so
        // most models have an optimum; the rest are equations, ranges and the other side.
        let (lower, upper) = match rng.next() % 8 {
            0 => (side, side),
            1 => (side, side + 3.0),
            2 => (f64::NEG_INFINITY, side),
            _ => (side, f64::INFINITY),
        };
        b.add_constraint(format!("r{i}"), &terms, lower, upper);
    }
    // A box on the continuous columns from the side an unbounded row would leave open.
    #[allow(clippy::cast_precision_loss)]
    for (k, &v) in z.iter().enumerate() {
        let cap = rng.range(15, 30) as f64;
        b.add_constraint(format!("cap{k}"), &[(v, 1.0)], -cap, cap);
    }
    let mut lp = b.build().unwrap();
    let mut types = vec![VarType::Integer; ints];
    types.extend(std::iter::repeat_n(VarType::Continuous, conts));
    lp.col_type = types;
    lp
}

#[test]
fn random_models_keep_their_status_and_optimum() {
    let mut rng = Lcg(2026);
    let mut tally = Tally::default();
    for i in 0..3000 {
        let lp = random_model(&mut rng);
        // The model as given, so the detection reads every shape the generator draws.
        let off = mip::solve(&lp, &as_given(false));
        let on = mip::solve(&lp, &as_given(true));
        let fired = on.implied_integers > 0;
        tally.models += 1;
        tally.fired += u32::from(fired);
        assert_eq!(off.implied_integers, 0, "model {i}");
        assert_eq!(off.status, on.status, "model {i}: fired {fired}");
        match off.status {
            mip::Status::Optimal => {
                tally.optimal += 1;
                tally.fired_optimal += u32::from(fired);
                assert_same_optimum(&format!("model {i} (fired {fired})"), &lp, &off, &on);
            }
            mip::Status::Infeasible => tally.infeasible += 1,
            _ => tally.other += 1,
        }
    }
    // The sweep is evidence only where the lattice was found on models with an optimum, and
    // where it was refused on others.
    assert!(
        tally.fired_optimal >= 300 && tally.optimal - tally.fired_optimal >= 300,
        "of {} models: {} optimal ({} with the lattice), {} infeasible, {} other; the lattice \
         was found on {}",
        tally.models,
        tally.optimal,
        tally.fired_optimal,
        tally.infeasible,
        tally.other,
        tally.fired
    );
}
