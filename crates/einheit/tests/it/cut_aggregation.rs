//! Aggregated c-MIR's correctness gate ([`einheit::mip::cuts::aggregate`],
//! [`mip::Options::aggregation_cuts`]):
//!
//! 1. **No feasible point is ever removed.** On small random fixed-charge flow models (flows
//!    bounded by binary arcs through variable-bound rows, node balance rows, a budget row over the
//!    arcs), aggregated cuts are separated at the LP optimum and at random interior points. For
//!    each cut and every binary vector, an LP over the flows maximizes the cut's activity on the
//!    model with the binaries fixed: the maximum must not exceed the cut's right-hand side.
//! 2. **The mechanism fires.** The battery produces cuts, and cuts that separate the point.
//! 3. **The search proves the optimum** with root cuts and aggregation on, at one and four
//!    racers, against the optimum enumerated over the binaries.
//! 4. **The loop's cuts hold too.** On small fixed-charge networks the root loop runs with
//!    aggregation over its own relaxation, the kept cuts among the rows it combines, and every
//!    cut it pools is checked against every binary vector.
//! 5. **Aggregation combines the loop's own cuts.** On a larger network the loop reaches a bound
//!    that aggregating the model's rows alone does not.
//!
//! Arms 1, 3 and 4 run under both [`AggregationRules`]: the nearest rules and the signed ones.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Options, PresolveMode, Sense, Status, VarType, solve};
use einheit::mip::cuts::{
    AggregationRules, Aggregator, Cut, ManagerParams, MirParams, RootCutParams, RowView,
    root_cut_loop, separate_aggregated,
};
use einheit::model::ModelBuilder;

const RULES: [AggregationRules; 2] = [AggregationRules::Nearest, AggregationRules::Signed];
use einheit::mip;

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

/// The size of a [`network_model`]: node count, extra arcs beyond the spanning ones, sink count
/// (inclusive ranges) and the arcs' capacity.
struct NetworkShape {
    nodes: (i64, i64),
    extra_arcs: (i64, i64),
    sinks: (i64, i64),
    cap: f64,
}

/// A fixed-charge network: node 0 is the source, the last one to four nodes are sinks with
/// integer demands, the others pass flow through. Arc `a` from `u` to `v` carries `x_a ∈ [0, cap]`
/// with `x_a ≤ cap·y_a`, `y_a` binary; a spanning set of arcs keeps every node reachable, random
/// arcs are added on top; one balance row per node (`inflow − outflow` = its demand, the
/// source's the negated total). Columns `0..k` are the flows, `k..2k` the binaries.
fn network_model(rng: &mut Lcg, shape: &NetworkShape) -> (Model, usize) {
    let nodes = rng.int(shape.nodes.0, shape.nodes.1) as usize;
    let mut arcs: Vec<(usize, usize)> = Vec::new();
    for v in 1..nodes {
        arcs.push((rng.int(0, v as i64 - 1) as usize, v));
    }
    for _ in 0..rng.int(shape.extra_arcs.0, shape.extra_arcs.1) {
        let u = rng.int(0, nodes as i64 - 1) as usize;
        let v = rng.int(1, nodes as i64 - 1) as usize;
        if u != v && !arcs.contains(&(u, v)) {
            arcs.push((u, v));
        }
    }
    let k = arcs.len();
    let mut b = ModelBuilder::new();
    let x: Vec<_> = (0..k)
        .map(|a| b.add_var(format!("x{a}"), rng.int(1, 5) as f64, 0.0, shape.cap))
        .collect();
    let y: Vec<_> = (0..k)
        .map(|a| b.add_var(format!("y{a}"), rng.int(20, 90) as f64, 0.0, 1.0))
        .collect();
    for a in 0..k {
        b.add_constraint(
            format!("cap{a}"),
            &[(x[a], 1.0), (y[a], -shape.cap)],
            f64::NEG_INFINITY,
            0.0,
        );
    }
    let mut demand = vec![0.0; nodes];
    let mut total = 0.0;
    for s in 0..rng.int(shape.sinks.0, shape.sinks.1) as usize {
        let d = rng.int(2, 15) as f64;
        demand[nodes - 1 - s] += d;
        total += d;
    }
    demand[0] -= total;
    for (v, &d) in demand.iter().enumerate() {
        let mut row = Vec::new();
        for (a, &(p, q)) in arcs.iter().enumerate() {
            if q == v {
                row.push((x[a], 1.0));
            }
            if p == v {
                row.push((x[a], -1.0));
            }
        }
        if !row.is_empty() {
            b.add_constraint(format!("node{v}"), &row, d, d);
        }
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

/// The root loop with aggregation under `rules` and every budget open, so the loop runs until
/// its separators find nothing or its rounds are spent.
fn open_loop(rules: AggregationRules) -> RootCutParams<'static> {
    RootCutParams {
        aggregation: true,
        aggregation_rules: rules,
        max_rounds: 50,
        pool_share: f64::INFINITY,
        tailoff: 0.0,
        ..RootCutParams::default()
    }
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

/// Arm 1 and 2: 300 random flow models, cuts separated at the LP optimum and at two random
/// points of the box; every cut checked against every binary vector.
#[test]
fn aggregated_cuts_never_remove_a_feasible_point() {
    let mut rng = Lcg(2001);
    let params = MirParams::default();
    // Validity is the arm under test: derive every candidate up to the cap, parallel ones
    // too, so the battery checks as many cuts as the screen finds.
    let select = ManagerParams {
        min_efficacy: 1e-6,
        max_parallelism: 1.0,
        max_per_round: 50,
        ..ManagerParams::default()
    };
    let (mut produced, mut separating) = ([0u32; 2], [0u32; 2]);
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
                .map(|j| {
                    let hi = lp.col_upper[j];
                    hi * rng.int(1, 15) as f64 / 16.0
                })
                .collect();
            points.push(p);
        }
        for (r, x) in RULES
            .iter()
            .flat_map(|&r| points.iter().map(move |x| (r, x)))
        {
            let cuts = separate_aggregated(&lp, &rows, &agg, x, &params, r, &select, None);
            let arm = usize::from(r == AggregationRules::Signed);
            for cut in &cuts {
                produced[arm] += 1;
                separating[arm] += u32::from(cut.violation(x) > 1e-6);
                for ys in 0..(1u32 << k) {
                    if let Some(top) = max_activity(&lp, k, ys, cut) {
                        // The probe LP holds its rows to its feasibility tolerance, so its
                        // maximum may pass a valid cut by that tolerance times the cut's scale;
                        // a cut that removes a feasible point passes it by far more.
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
    eprintln!("{produced:?} aggregated cuts (nearest, signed), {separating:?} separating");
    for arm in 0..2 {
        assert!(
            produced[arm] >= 100,
            "battery vacuous: only {produced:?} cuts"
        );
        assert!(
            separating[arm] >= 50,
            "only {separating:?} cuts separate their point"
        );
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

/// Arm 3: the search with root cuts and aggregation proves the enumerated optimum on 120 flow
/// models, at one racer and at four, under both rules.
#[test]
fn the_search_with_aggregated_cuts_proves_the_enumerated_optimum() {
    let mut rng = Lcg(1999);
    let mut pooled = [0u64; 2];
    for model in 0..120 {
        let (lp, k) = flow_model(&mut rng);
        let want = enumerated_optimum(&lp, k);
        for (racers, rules) in [1, 4].into_iter().flat_map(|r| RULES.map(|u| (r, u))) {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(racers),
                    root_cuts: true,
                    aggregation_cuts: true,
                    aggregation_rules: rules,
                    // Far above any model here: a cut that removes the optimum's subtree makes
                    // the search end on a wrong value, and this keeps a runaway from hanging.
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                }
                .with_brancher(
                    mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                ),
            );
            let what = format!("model {model}, {racers} racers, {rules:?}");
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
            pooled[usize::from(rules == AggregationRules::Signed)] += got.root_cuts_agg;
        }
    }
    eprintln!("{pooled:?} aggregated cuts pooled (nearest, signed)");
    assert!(
        pooled.iter().all(|&p| p > 0),
        "no aggregated cut was ever pooled under some rules: {pooled:?}"
    );
}

/// Arm 4: on 100 small networks (at most 7 arcs), the root loop with aggregation over its own
/// relaxation, under both rules; every pooled cut is checked against every binary vector.
#[test]
fn the_loops_cuts_never_remove_a_feasible_point() {
    for rules in RULES {
        the_loops_cuts_hold(rules);
    }
}

fn the_loops_cuts_hold(rules: AggregationRules) {
    let mut rng = Lcg(77);
    let shape = NetworkShape {
        nodes: (3, 5),
        extra_arcs: (1, 4),
        sinks: (1, 2),
        cap: 40.0,
    };
    let (mut checked, mut aggregated) = (0u32, 0u64);
    let mut model = 0;
    while model < 100 {
        let (lp, k) = network_model(&mut rng, &shape);
        if k > 7 {
            continue;
        }
        model += 1;
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        let run = root_cut_loop(&lp, &root, &lp_opts(), &open_loop(rules), None, 0.0);
        aggregated += run.pool_aggregated;
        for cut in run.pool.cuts() {
            checked += 1;
            for ys in 0..(1u32 << k) {
                if let Some(top) = max_activity(&lp, k, ys, cut) {
                    let scale: f64 = cut.coefs.iter().map(|c| c.abs() * shape.cap).sum();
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
    eprintln!("{rules:?}: {checked} pooled cuts checked, {aggregated} of them aggregated");
    assert!(checked >= 200, "battery vacuous: only {checked} cuts");
    assert!(
        aggregated >= 100,
        "only {aggregated} aggregated cuts pooled"
    );
}

/// Arm 6: the search with root cuts and aggregation under the signed rules proves the
/// enumerated optimum on 40 small fixed-charge networks (at most 7 arcs), at one racer and at
/// four: the rules that follow flows along paths change which cuts the networks get.
#[test]
fn the_search_on_networks_under_the_signed_rules_proves_the_enumerated_optimum() {
    let mut rng = Lcg(78);
    let shape = NetworkShape {
        nodes: (3, 5),
        extra_arcs: (1, 4),
        sinks: (1, 2),
        cap: 40.0,
    };
    let (mut model, mut pooled) = (0, 0u64);
    while model < 40 {
        let (lp, k) = network_model(&mut rng, &shape);
        if k > 7 {
            continue;
        }
        model += 1;
        let want = enumerated_optimum(&lp, k);
        for racers in [1, 4] {
            let got = mip::solve(
                &lp,
                &mip::Options {
                    workers: Some(racers),
                    root_cuts: true,
                    aggregation_cuts: true,
                    aggregation_rules: AggregationRules::Signed,
                    node_limit: Some(50_000),
                    ..mip::Options::default()
                }
                .with_brancher(
                    mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                ),
            );
            let what = format!("network {model}, {racers} racers");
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
            pooled += got.root_cuts_agg;
        }
    }
    eprintln!("{pooled} aggregated cuts pooled on the networks");
    assert!(
        pooled > 0,
        "no aggregated cut was ever pooled on the networks"
    );
}

/// Arm 5: a 27-arc network (the 400th draw of this stream) on which aggregating the loop's own
/// cuts with the model's rows closes the root gap: the loop ends at 477, the optimum's value, where
/// combining the model's rows alone stops at 462.9.
#[test]
fn aggregation_combines_the_loops_own_cuts() {
    let mut rng = Lcg(77);
    let shape = NetworkShape {
        nodes: (8, 14),
        extra_arcs: (8, 20),
        sinks: (2, 4),
        cap: 100.0,
    };
    let mut drawn = network_model(&mut rng, &shape);
    for _ in 0..399 {
        drawn = network_model(&mut rng, &shape);
    }
    let (lp, k) = drawn;
    assert_eq!(k, 27, "the stream no longer draws the pinned network");
    let root = solve(&lp, &lp_opts());
    assert_eq!(root.status, Status::Optimal);
    let run = root_cut_loop(
        &lp,
        &root,
        &lp_opts(),
        &open_loop(AggregationRules::Nearest),
        None,
        0.0,
    );
    assert!(
        run.bound_after >= 477.0 - 1e-6,
        "the loop ended at {} (the model's rows alone reach 462.9)",
        run.bound_after
    );
}
