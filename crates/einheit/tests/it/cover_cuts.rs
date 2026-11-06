//! Lifted cover cuts' correctness gate ([`mip::Options::cover_cuts`], `MirParams::cover_cuts`):
//!
//! 1. **No feasible point is ever removed.** On small random fixed-charge flow models, cuts are
//!    separated by aggregation with covers on, at the LP optimum and at random points of the box;
//!    each is checked against every binary vector by an LP over the flows.
//! 2. **The mechanism fires.** Covers on changes the separated cuts on some models.
//! 3. **The search proves the optimum** with covers on, at one and four racers, against the
//!    optimum enumerated over the binaries.

#![cfg(feature = "mip")]

use einheit::lp::{Lp, Options, PresolveMode, Sense, Status, VarType, solve};
use einheit::mip;
use einheit::mip::cuts::{
    AggregationRules, Aggregator, CoverChoice, Cut, ManagerParams, MirParams, RowView,
    separate_aggregated,
};
use einheit::model::LpBuilder;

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
fn flow_model(rng: &mut Lcg) -> (Lp, usize) {
    let k = rng.int(3, 5) as usize;
    let mut b = LpBuilder::new();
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
fn with_binaries(lp: &Lp, k: usize, ys: u32) -> Lp {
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
fn max_activity(lp: &Lp, k: usize, ys: u32, cut: &Cut) -> Option<f64> {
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
fn enumerated_optimum(lp: &Lp, k: usize) -> Option<f64> {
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
                    racers,
                    root_cuts: true,
                    cut_aggregation: true,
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
