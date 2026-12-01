//! Screen indicator coupling ([`mip::Options::indicator_coupling`]), its big-M rows
//! ([`mip::Options::indicator_big_m_rows`]) and indicator hull cuts
//! ([`mip::Options::indicator_cuts`]) on seeded indicator models.
//!
//! Three families, each drawn from a seed:
//!
//! * `facility` — uncapacitated fixed-charge facility location: open `y_i` at cost `f_i`, ship
//!   `x_ij ∈ [0, d_j]`, meet every demand; `y_i = 0 ⇒ Σ_j x_ij ≤ 0`. Every row is bounded, so every
//!   side is coupled.
//! * `subset` — least-absolute-deviation regression with at most `k` nonzero coefficients:
//!   `β_j ∈ [−U, U]`, `chosen_j = 0 ⇒ β_j = 0`, `Σ chosen ≤ k`. Every side is coupled.
//! * `control` — `facility` with `x_ij` unbounded above in its bounds. The demand rows still
//!   bound every flow, and coupling reads the bounds the rows imply, so every side is coupled.
//!
//! Each instance is solved native in five arms — coupling off and on, each with hull cuts off and
//! on, and coupling with big-M rows — and, for `facility` and `subset`, as the big-M formulation
//! the coupling reproduces; each with node propagation off and on, one racer, so a node count is
//! the same run to run.
//!
//! ```text
//! cargo run --release -p einheit --example indicator_coupling_screen -- \
//!     [--seeds N] [--time-limit S] [--node-limit N] [--facility F,C] \
//!     [--subset P,M,K,S,U] [--shuffle-support]
//! ```
//!
//! `--facility F,C` sets the facilities and customers (default `10,25`). `--subset P,M,K,S,U` sets
//! the features, samples, nonzero limit, true support size and coefficient bound (default
//! `12,40,3,3,10`). The true support is the first `S` features unless `--shuffle-support` draws
//! it at random positions.
//!
//! Prints one `key=value` line per solve.

use einheit::lp::{Model, VarType};
use einheit::mip;
use einheit::mip::Indicator;
use einheit::model::ModelBuilder;
use std::time::Instant;

const INF: f64 = f64::INFINITY;

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1))
    }

    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    /// An integer in `lo..=hi`.
    fn int(&mut self, lo: u64, hi: u64) -> f64 {
        (lo + self.next() % (hi - lo + 1)) as f64
    }

    /// A value in `[-1, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() % 2_000_001) as f64 / 1_000_000.0 - 1.0
    }
}

/// Fixed-charge facility location: `f` facilities, `c` customers. `bounded`: `x_ij ≤ d_j`;
/// otherwise `x_ij` is unbounded above. `native`: the links as indicators; otherwise as big-M rows
/// `Σ_j x_ij ≤ (Σ_j d_j)·y_i`.
fn facility(seed: u64, f: usize, c: usize, bounded: bool, native: bool) -> mip::IndicatorModel {
    let mut rng = Lcg::new(seed);
    let fixed: Vec<f64> = (0..f).map(|_| rng.int(20, 60)).collect();
    let demand: Vec<f64> = (0..c).map(|_| rng.int(1, 10)).collect();
    let cost: Vec<Vec<f64>> = (0..f)
        .map(|_| (0..c).map(|_| rng.int(1, 20)).collect())
        .collect();
    let mut b = ModelBuilder::new();
    let y: Vec<_> = (0..f)
        .map(|i| b.add_var(format!("y{i}"), fixed[i], 0.0, 1.0))
        .collect();
    let x: Vec<Vec<_>> = (0..f)
        .map(|i| {
            (0..c)
                .map(|j| {
                    let ub = if bounded { demand[j] } else { INF };
                    b.add_var(format!("x{i}_{j}"), cost[i][j], 0.0, ub)
                })
                .collect()
        })
        .collect();
    for j in 0..c {
        let row: Vec<_> = (0..f).map(|i| (x[i][j], 1.0)).collect();
        b.add_constraint(format!("demand{j}"), &row, demand[j], demand[j]);
    }
    let big_m: f64 = demand.iter().sum();
    if !native {
        for i in 0..f {
            let mut row: Vec<_> = (0..c).map(|j| (x[i][j], 1.0)).collect();
            row.push((y[i], -big_m));
            b.add_constraint(format!("link{i}"), &row, -INF, 0.0);
        }
    }
    let mut lp = b.build().expect("a facility model builds");
    lp.col_type = [vec![VarType::Binary; f], vec![VarType::Continuous; f * c]].concat();
    let indicators = if native {
        (0..f)
            .map(|i| Indicator {
                z: i,
                active: false,
                cols: (0..c).map(|j| f + i * c + j).collect(),
                vals: vec![1.0; c],
                lo: -INF,
                hi: 0.0,
            })
            .collect()
    } else {
        Vec::new()
    };
    mip::IndicatorModel { lp, indicators }
}

/// The `subset` family's shape.
#[derive(Clone, Copy)]
struct SubsetShape {
    /// Features.
    p: usize,
    /// Samples.
    m: usize,
    /// Nonzero coefficients allowed.
    k: usize,
    /// Features with a nonzero true coefficient.
    support: usize,
    /// The bound on every coefficient.
    u: f64,
    /// Whether the true support is drawn at random positions.
    shuffle: bool,
}

/// Least-absolute-deviation regression over `p` features and `m` samples, at most `k` nonzero
/// coefficients, each in `[-U, U]`. `native`: `chosen_j = 0 ⇒ β_j = 0`; otherwise
/// `−U·chosen_j ≤ β_j ≤ U·chosen_j`.
fn subset(seed: u64, shape: SubsetShape, native: bool) -> mip::IndicatorModel {
    let SubsetShape {
        p,
        m,
        k,
        support,
        u,
        shuffle,
    } = shape;
    let mut rng = Lcg::new(seed);
    let mut truth = vec![0.0; p];
    if shuffle {
        let mut idx: Vec<usize> = (0..p).collect();
        for i in 0..support {
            let r = i + (rng.next() as usize) % (p - i);
            idx.swap(i, r);
        }
        for &j in &idx[..support] {
            truth[j] = rng.int(1, 5);
        }
    } else {
        for t in &mut truth[..support] {
            *t = rng.int(1, 5);
        }
    }
    let data: Vec<Vec<f64>> = (0..m)
        .map(|_| (0..p).map(|_| rng.unit()).collect())
        .collect();
    let target: Vec<f64> = data
        .iter()
        .map(|row| row.iter().zip(&truth).map(|(a, t)| a * t).sum::<f64>() + 0.3 * rng.unit())
        .collect();
    let mut b = ModelBuilder::new();
    let beta: Vec<_> = (0..p)
        .map(|j| b.add_var(format!("beta{j}"), 0.0, -u, u))
        .collect();
    let chosen: Vec<_> = (0..p)
        .map(|j| b.add_var(format!("chosen{j}"), 0.0, 0.0, 1.0))
        .collect();
    let up: Vec<_> = (0..m)
        .map(|i| b.add_var(format!("up{i}"), 1.0, 0.0, INF))
        .collect();
    let down: Vec<_> = (0..m)
        .map(|i| b.add_var(format!("down{i}"), 1.0, 0.0, INF))
        .collect();
    for i in 0..m {
        let mut row: Vec<_> = (0..p).map(|j| (beta[j], data[i][j])).collect();
        row.push((up[i], 1.0));
        row.push((down[i], -1.0));
        b.add_constraint(format!("fit{i}"), &row, target[i], target[i]);
    }
    let count: Vec<_> = chosen.iter().map(|&c| (c, 1.0)).collect();
    b.add_constraint("count", &count, -INF, k as f64);
    if !native {
        for j in 0..p {
            b.add_constraint(
                format!("above{j}"),
                &[(beta[j], 1.0), (chosen[j], -u)],
                -INF,
                0.0,
            );
            b.add_constraint(
                format!("below{j}"),
                &[(beta[j], 1.0), (chosen[j], u)],
                0.0,
                INF,
            );
        }
    }
    let mut lp = b.build().expect("a subset model builds");
    lp.col_type = [
        vec![VarType::Continuous; p],
        vec![VarType::Binary; p],
        vec![VarType::Continuous; 2 * m],
    ]
    .concat();
    let indicators = if native {
        (0..p)
            .map(|j| Indicator {
                z: p + j,
                active: false,
                cols: vec![j],
                vals: vec![1.0],
                lo: 0.0,
                hi: 0.0,
            })
            .collect()
    } else {
        Vec::new()
    };
    mip::IndicatorModel { lp, indicators }
}

fn arg(args: &[String], name: &str, default: f64) -> f64 {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map_or(default, |v| v.parse().expect("a number"))
}

/// A comma-separated list of numbers after `name`, or `default`.
fn list(args: &[String], name: &str, default: &[f64]) -> Vec<f64> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map_or_else(
            || default.to_vec(),
            |v| v.split(',').map(|x| x.parse().expect("a number")).collect(),
        )
}

fn report(family: &str, seed: u64, arm: &str, propagation: bool, sol: &mip::Solution, secs: f64) {
    println!(
        "family={family} seed={seed} arm={arm} propagation={propagation} status={} objective={:.9} \
         root_lp_bound={:.9} nodes={} lp_iters={} secs={secs:.3} couplings={} \
         indicator_branches={} root_cut_bound={:.9} root_cuts={} root_cuts_indicator={}",
        sol.status.as_str(),
        sol.objective,
        sol.root_lp_bound,
        sol.nodes,
        sol.lp_iters,
        sol.indicator_couplings,
        sol.indicator_branches,
        sol.root_cut_bound,
        sol.root_cuts,
        sol.root_cuts_indicator,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let seeds = arg(&args, "--seeds", 5.0) as u64;
    let time_limit = arg(&args, "--time-limit", 30.0);
    let node_limit = arg(&args, "--node-limit", 200_000.0) as u64;
    let fc = list(&args, "--facility", &[10.0, 25.0]);
    let (f, c) = (fc[0] as usize, fc[1] as usize);
    let sv = list(&args, "--subset", &[12.0, 40.0, 3.0, 3.0, 10.0]);
    let shape = SubsetShape {
        p: sv[0] as usize,
        m: sv[1] as usize,
        k: sv[2] as usize,
        support: sv[3] as usize,
        u: sv[4],
        shuffle: args.iter().any(|a| a == "--shuffle-support"),
    };
    let options =
        |propagation: bool, indicator_coupling: bool, indicator_cuts: bool| mip::Options {
            workers: Some(1),
            time_limit: Some(time_limit),
            node_limit: Some(node_limit),
            propagation,
            indicator_coupling,
            indicator_cuts,
            ..mip::Options::default()
        };
    let solve_lp = |lp: &Model, propagation: bool| {
        let start = Instant::now();
        let sol = mip::solve(
            lp,
            &options(propagation, false, false)
                .with_brancher(mip::BranchingRule::most_fractional()),
        );
        (sol, start.elapsed().as_secs_f64())
    };
    let solve_native = |model: &mip::IndicatorModel,
                        propagation: bool,
                        coupling: bool,
                        cuts: bool,
                        big_m_rows: bool| {
        let opts = mip::Options {
            indicator_big_m_rows: big_m_rows,
            ..options(propagation, coupling, cuts)
        };
        let start = Instant::now();
        let sol = mip::solve_model(model, &opts);
        (sol, start.elapsed().as_secs_f64())
    };
    for seed in 1..=seeds {
        let families: [(&str, mip::IndicatorModel, Option<Model>); 3] = [
            (
                "facility",
                facility(seed, f, c, true, true),
                Some(facility(seed, f, c, true, false).lp),
            ),
            (
                "subset",
                subset(seed, shape, true),
                Some(subset(seed, shape, false).lp),
            ),
            ("control", facility(seed, f, c, false, true), None),
        ];
        for (family, native, big_m) in &families {
            for propagation in [false, true] {
                if let Some(lp) = big_m {
                    let (sol, secs) = solve_lp(lp, propagation);
                    report(family, seed, "big_m", propagation, &sol, secs);
                }
                for (arm, coupling, cuts, big_m_rows) in [
                    ("native", false, false, false),
                    ("coupled", true, false, false),
                    ("cuts", false, true, false),
                    ("coupled_cuts", true, true, false),
                    ("coupled_big_m", true, false, true),
                ] {
                    let (sol, secs) = solve_native(native, propagation, coupling, cuts, big_m_rows);
                    report(family, seed, arm, propagation, &sol, secs);
                }
            }
        }
    }
}
