//! Lifted cover cuts' correctness gate ([`mip::Options::cover_cuts`], `MirParams::cover_cuts`):
//!
//! 1. **No feasible point is ever removed.** On small random fixed-charge flow models, cuts are
//!    separated by aggregation with covers on, at the LP optimum and at random points of the box;
//!    each is checked against every binary vector by an LP over the flows.
//! 2. **The mechanism fires.** Covers on changes the separated cuts on some models.
//! 3. **The search proves the optimum** with covers on, at one and four racers, against the
//!    optimum enumerated over the binaries.
//! 4. **Decimal data.** The models above sit on a half grid, which binary floating point holds
//!    exactly. On knapsacks whose weights are hundredths, where a packing that fills the capacity
//!    on paper exceeds it by a rounding error, the search still proves the optimum enumerated in
//!    whole hundredths.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Options, PresolveMode, Sense, Status, VarType, solve};
use einheit::mip;
use einheit::mip::cuts::{
    AggregationRules, Aggregator, CoverChoice, Cut, ManagerParams, MirParams, RowView,
    separate_aggregated,
};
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

/// A fixed-charge flow model: `k` arcs, arc `a` carries a flow `x_a ∈ [0, 8]` bounded by
/// `x_a ≤ u_a·y_a` with `y_a` binary (`u_a` on a half grid); one or two node rows over subsets of
/// the flows with `±1` coefficients, each an equality or a `≥` demand (on a quarter grid); and,
/// sometimes, a budget row `Σ y ≤ B`. Columns `0..k` are the flows, `k..2k` the binaries. The
/// objective charges each flow and each arc.
fn flow_model(rng: &mut Lcg) -> (Model, usize) {
    let k = rng.int(3, 5) as usize;
    let mut b = ModelBuilder::new();
    let x: Vec<_> = (0..k)
        .map(|a| b.add_var(format!("x{a}"), rng.int(1, 4) as f64, 0.0, 8.0))
        .collect();
    let y: Vec<_> = (0..k)
        .map(|a| b.add_var(format!("y{a}"), rng.int(2, 9) as f64, 0.0, 1.0))
        .collect();
    for a in 0..k {
        let u = rng.int(2, 12) as f64 / 2.0;
        b.add_constraint(
            format!("cap{a}"),
            &[(x[a], 1.0), (y[a], -u)],
            f64::NEG_INFINITY,
            0.0,
        );
    }
    let nodes = rng.int(1, 2);
    for v in 0..nodes {
        let mut row = Vec::new();
        for &xa in &x {
            match rng.int(0, 3) {
                0 => row.push((xa, -1.0)),
                1 | 2 => row.push((xa, 1.0)),
                _ => {}
            }
        }
        if row.is_empty() {
            row.push((x[0], 1.0));
        }
        let d = rng.int(2, 24) as f64 / 4.0;
        let (lo, hi) = if rng.int(0, 1) == 0 {
            (d, d)
        } else {
            (d, f64::INFINITY)
        };
        b.add_constraint(format!("node{v}"), &row, lo, hi);
    }
    if rng.int(0, 2) == 0 {
        let row: Vec<_> = y.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint(
            "budget",
            &row,
            f64::NEG_INFINITY,
            rng.int(1, k as i64) as f64,
        );
    }
    let mut lp = b.build().unwrap();
    lp.col_type = (0..2 * k)
        .map(|j| {
            if j < k {
                VarType::Continuous
            } else {
                VarType::Binary
            }
        })
        .collect();
    (lp, k)
}

fn lp_opts() -> Options {
    Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

/// `lp` with its binaries (columns `k..2k`) fixed at `ys`.
fn with_binaries(lp: &Model, k: usize, ys: u32) -> Model {
    let mut fixed = lp.clone();
    for a in 0..k {
        let v = f64::from((ys >> a) & 1);
        fixed.col_lower[k + a] = v;
        fixed.col_upper[k + a] = v;
    }
    fixed
}

/// The largest activity of `cut` over the feasible points of `lp` with its binaries at `ys`;
/// `None` when that restriction is infeasible.
fn max_activity(lp: &Model, k: usize, ys: u32, cut: &Cut) -> Option<f64> {
    let mut probe = with_binaries(lp, k, ys);
    probe.sense = Sense::Maximize;
    probe.obj = vec![0.0; lp.num_cols()];
    probe.obj_offset = 0.0;
    for (&j, &c) in cut.cols.iter().zip(&cut.coefs) {
        probe.obj[j] = c;
    }
    let sol = solve(&probe, &lp_opts());
    match sol.status {
        Status::Optimal => Some(sol.objective),
        Status::Infeasible => None,
        other => panic!("validity probe ended {other:?}"),
    }
}

/// The optimum over every binary vector, each restriction's flows solved as an LP.
fn enumerated_optimum(lp: &Model, k: usize) -> Option<f64> {
    (0..(1u32 << k))
        .filter_map(|ys| {
            let sol = solve(&with_binaries(lp, k, ys), &lp_opts());
            (sol.status == Status::Optimal).then_some(sol.objective)
        })
        .fold(None, |best, v| Some(best.map_or(v, |b: f64| b.min(v))))
}

/// Arms 1 and 2: 300 random flow models, cuts separated with covers on at the LP optimum and at
/// two random points; every cut checked against every binary vector.
#[test]
fn cover_cuts_never_remove_a_feasible_point() {
    let mut rng = Lcg(3260);
    // Both cover choices, alternating by point.
    let covers = |choice: CoverChoice| MirParams {
        cover_cuts: true,
        cover_choice: choice,
        ..MirParams::default()
    };
    // Validity is the arm under test: derive every candidate up to the cap, parallel ones too.
    let select = ManagerParams {
        min_efficacy: 1e-6,
        max_parallelism: 1.0,
        max_per_round: 50,
        ..ManagerParams::default()
    };
    let (mut produced, mut changed, mut knapsack) = (0u32, 0u32, 0u32);
    for model in 0..300 {
        let (lp, k) = flow_model(&mut rng);
        let rows = RowView::new(&lp);
        let agg = Aggregator::new(&lp, &rows);
        let root = solve(&lp, &lp_opts());
        let mut points = Vec::new();
        if root.status == Status::Optimal {
            points.push(root.x.clone());
        }
        for _ in 0..2 {
            let p: Vec<f64> = (0..2 * k)
                .map(|j| lp.col_upper[j] * rng.int(1, 15) as f64 / 16.0)
                .collect();
            points.push(p);
        }
        for (p, x) in points.iter().enumerate() {
            let rules = AggregationRules::Signed;
            let choice = if (model + p) % 2 == 0 {
                CoverChoice::Value
            } else {
                CoverChoice::Knapsack
            };
            let cuts =
                separate_aggregated(&lp, &rows, &agg, x, &covers(choice), rules, &select, None);
            let plain = separate_aggregated(
                &lp,
                &rows,
                &agg,
                x,
                &MirParams::default(),
                rules,
                &select,
                None,
            );
            changed += u32::from(cuts != plain);
            if choice == CoverChoice::Knapsack {
                knapsack += u32::from(cuts != plain);
            }
            for cut in &cuts {
                produced += 1;
                for ys in 0..(1u32 << k) {
                    if let Some(top) = max_activity(&lp, k, ys, cut) {
                        // The probe LP holds its rows to its feasibility tolerance; a cut that
                        // removes a feasible point passes it by far more.
                        let scale: f64 = cut.coefs.iter().map(|c| c.abs() * 8.0).sum();
                        let slack = 1e-6 * (1.0 + scale + cut.rhs.abs());
                        assert!(
                            top <= cut.rhs + slack,
                            "model {model}: {cut:?} removes a feasible point with binaries \
                             {ys:0k$b}: activity {top} > {}",
                            cut.rhs
                        );
                    }
                }
            }
        }
    }
    eprintln!("{produced} cuts with covers on, {changed} separations changed by them");
    assert!(produced >= 100, "battery vacuous: only {produced} cuts");
    assert!(changed >= 20, "covers changed only {changed} separations");
    assert!(
        knapsack >= 10,
        "knapsack covers changed only {knapsack} separations"
    );
}

/// Arm 3: the search with root cuts, aggregation and covers proves the enumerated optimum on
/// 120 flow models, at one racer and at four.
#[test]
fn the_search_with_cover_cuts_proves_the_enumerated_optimum() {
    let mut rng = Lcg(3261);
    for model in 0..120 {
        let (lp, k) = flow_model(&mut rng);
        let want = enumerated_optimum(&lp, k);
        for racers in [1, 4] {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(racers),
                    root_cuts: true,
                    aggregation_cuts: true,
                    cover_cuts: true,
                    // A runaway search ends here instead of hanging; no model comes near it.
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
        }
    }
}

/// Maximize `2a + 1.5b + c` over binaries with `0.25a + 0.2b + 0.1c ≤ 0.3`. On paper `b` and `c`
/// fill the knapsack, and the optimum is 2.5. In binary floating point their activity is
/// `0.30000000000000004`, inside the feasibility tolerance.
fn three_item_knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("a", 2.0, 0.0, 1.0);
    let y = b.add_var("b", 1.5, 0.0, 1.0);
    let z = b.add_var("c", 1.0, 0.0, 1.0);
    b.add_constraint(
        "cap",
        &[(x, 0.25), (y, 0.2), (z, 0.1)],
        f64::NEG_INFINITY,
        0.3,
    );
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 3];
    lp
}

/// The pin of a wrong answer: the root's point is `(0.8, 0, 1)`, its cover is `{a, c}`, and the
/// lifting gave `b` the coefficient 1 on a margin of `2.8e-17`. The cut `a + b + c ≤ 1` removed
/// `b = c = 1`, and the search at one racer reported 2 as the optimum.
#[test]
fn a_lifted_cover_keeps_the_packing_that_fills_the_knapsack() {
    let lp = three_item_knapsack();
    for presolve in [false, true] {
        let got = mip::solve(
            &lp,
            &mip::Options {
                // One racer: with several, a heuristic's point can report 2.5 beside the wrong
                // bound.
                workers: Some(1),
                presolve,
                ..mip::Options::default()
            },
        );
        assert_eq!(got.status, mip::Status::Optimal, "presolve {presolve}");
        assert!(
            (got.objective - 2.5).abs() < 1e-9,
            "presolve {presolve}: covers moved the optimum to {}",
            got.objective
        );
        // The fixture's premise: the root LP is fractional at 2.6, so the cut loop separates on
        // this model. That the cover of `{a, c}` is the cut the step decides is pinned on the
        // separator itself, in `cover.rs`.
        assert!(
            (got.root_lp_bound - 2.6).abs() < 1e-9 && got.root_cuts >= 1,
            "presolve {presolve}: root LP {}, {} cuts",
            got.root_lp_bound,
            got.root_cuts
        );
    }
}

/// A knapsack over 3 to 7 binaries whose weights are whole twentieths up to 0.6 and whose
/// capacity is the weight of a random packing, so some packing fills it on paper. Returns the
/// model, its optimum enumerated in whole twentieths and tenths, and whether an optimal packing
/// fills the capacity on paper and exceeds it in binary floating point.
fn decimal_knapsack(rng: &mut Lcg) -> (Model, f64, bool) {
    let n = rng.int(3, 7) as usize;
    let weight: Vec<i64> = (0..n).map(|_| rng.int(1, 12)).collect();
    let profit: Vec<i64> = (0..n).map(|_| rng.int(1, 30)).collect();
    let packed: u32 = rng.int(1, (1 << n) - 1) as u32;
    let total = |set: u32, of: &[i64]| -> i64 {
        (0..n).filter(|&j| (set >> j) & 1 == 1).map(|j| of[j]).sum()
    };
    let cap = total(packed, &weight);
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), profit[j] as f64 / 10.0, 0.0, 1.0))
        .collect();
    let terms: Vec<_> = (0..n).map(|j| (vars[j], weight[j] as f64 / 20.0)).collect();
    b.add_constraint("cap", &terms, f64::NEG_INFINITY, cap as f64 / 20.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];

    let best = (0..1u32 << n)
        .filter(|&set| total(set, &weight) <= cap)
        .map(|set| total(set, &profit))
        .max()
        .expect("the empty packing fits");
    // An optimal packing that fills the capacity on paper and, summed in column order as the
    // search's check sums it, lands above the capacity's own rounding.
    let rounds_up = (0..1u32 << n).any(|set| {
        total(set, &weight) == cap
            && total(set, &profit) == best
            && (0..n)
                .filter(|&j| (set >> j) & 1 == 1)
                .map(|j| weight[j] as f64 / 20.0)
                .sum::<f64>()
                > cap as f64 / 20.0
    });
    (lp, best as f64 / 10.0, rounds_up)
}

/// Solve `count` decimal knapsacks at one racer with covers on, with presolve and without, and
/// once without covers, and hold each to the enumerated optimum. Returns how many models have an optimal packing that
/// exceeds the capacity by rounding, and on how many covers changed the root's cuts.
fn decimal_battery(seed: u64, count: usize) -> (usize, usize) {
    let mut rng = Lcg(seed);
    let (mut rounding, mut fired) = (0, 0);
    let mut wrong: Vec<String> = Vec::new();
    for model in 0..count {
        let (lp, want, rounds_up) = decimal_knapsack(&mut rng);
        rounding += usize::from(rounds_up);
        let solve = |presolve: bool, cover_cuts: bool| {
            mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(1),
                    presolve,
                    cover_cuts,
                    ..mip::Options::default()
                },
            )
        };
        let without = solve(false, false);
        if without.status != mip::Status::Optimal || (without.objective - want).abs() > 1e-9 {
            wrong.push(format!(
                "model {model}, covers off: {:?} {} against the enumerated {want}",
                without.status, without.objective
            ));
        }
        for presolve in [false, true] {
            let got = solve(presolve, true);
            if got.status != mip::Status::Optimal || (got.objective - want).abs() > 1e-9 {
                wrong.push(format!(
                    "model {model}, presolve {presolve}: {:?} {} against the enumerated {want}",
                    got.status, got.objective
                ));
            }
            if !presolve {
                fired += usize::from(got.root_cuts != without.root_cuts);
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {count} models:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(20)].join("\n")
    );
    eprintln!(
        "{count} knapsacks: {rounding} fill the capacity above its rounding, covers changed the \
         root's cuts on {fired}"
    );
    (rounding, fired)
}

#[test]
fn the_search_with_cover_cuts_proves_decimal_knapsacks() {
    let (rounding, fired) = decimal_battery(0xdec1, 2_000);
    // Non-vacuity: the battery holds the packings a rounding error puts above the capacity, and
    // covers act on its models.
    assert!(
        rounding >= 80,
        "{rounding} models fill the capacity above its rounding"
    );
    assert!(
        fired >= 100,
        "covers changed the root's cuts on {fired} models"
    );
}

#[test]
#[ignore = "thirty thousand models; nightly --run-ignored all"]
fn the_search_with_cover_cuts_proves_decimal_knapsacks_at_scale() {
    let (rounding, fired) = decimal_battery(0xdec2, 30_000);
    assert!(
        rounding >= 1_400,
        "{rounding} models fill the capacity above its rounding"
    );
    assert!(
        fired >= 1_700,
        "covers changed the root's cuts on {fired} models"
    );
}
