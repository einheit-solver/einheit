//! Check domain propagation against a known feasible point of a real instance.
//!
//! A tightening that removes a feasible point is a wrong answer waiting to happen, and the random
//! batteries in `tests/it/propagation.rs` only see the shapes their generator draws. This propagates
//! a real instance's root box, then many node boxes built around a point known to be feasible —
//! any solver's solution file (`name value` per line; absent names are 0) — and checks that the
//! point survives every one: each box is the model's with some integer columns fixed at the
//! point's values and some columns restricted to a range around it, and only those columns' rows
//! are seeded, as a node seeds its branching column's.
//!
//! ```text
//! cargo run --release -p einheit --example propagation_validity -- <instance.mps> \
//!     <point.sol> [--nodes N] [--seed S]
//! ```
//!
//! An integer column must keep the point's rounded value exactly; a continuous one within the
//! feasibility tolerance (a continuous bound is applied unwidened). Prints one `key=value` line
//! per fact; `violations=0` is the verdict, and each violation is printed below it.

use einheit::mip::propagate::{Infeasible, Propagator, RowView, Tolerances};
use einheit::model::mps;
use std::collections::HashMap;
use std::process::ExitCode;

const TOL: Tolerances = Tolerances {
    feas: 1e-6,
    int: 1e-6,
};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut nodes = 2000u64;
    let mut seed = 2652u64;
    let mut positional = Vec::new();
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--nodes" => nodes = it.next().and_then(|v| v.parse().ok()).unwrap_or(nodes),
            "--seed" => seed = it.next().and_then(|v| v.parse().ok()).unwrap_or(seed),
            _ => positional.push(a.clone()),
        }
    }
    if positional.len() != 2 {
        eprintln!("usage: propagation_validity <instance.mps> <point.sol> [--nodes N] [--seed S]");
        return ExitCode::FAILURE;
    }
    let text = std::fs::read_to_string(&positional[0]).expect("read the instance");
    let lp = mps::parse_mps(&text).expect("parse the instance");
    let sol = std::fs::read_to_string(&positional[1]).expect("read the point");
    let mut value: HashMap<&str, f64> = HashMap::new();
    for line in sol.lines() {
        let mut it = line.split_whitespace();
        if let (Some(name), Some(v)) = (it.next(), it.next())
            && let Ok(v) = v.parse::<f64>()
        {
            value.insert(name, v);
        }
    }
    let n = lp.num_cols();
    let x: Vec<f64> = (0..n)
        .map(|j| {
            let v = value.get(lp.col_names[j].as_str()).copied().unwrap_or(0.0);
            if lp.is_integer(j) { v.round() } else { v }
        })
        .collect();

    // How feasible the point itself is.
    let mut act = vec![0.0f64; lp.num_rows()];
    for (j, &v) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * v;
        }
    }
    let row_violation = (0..lp.num_rows())
        .map(|i| (lp.row_lower[i] - act[i]).max(act[i] - lp.row_upper[i]))
        .fold(0.0f64, f64::max);
    let bound_violation = (0..n)
        .map(|j| (lp.col_lower[j] - x[j]).max(x[j] - lp.col_upper[j]))
        .fold(0.0f64, f64::max);
    println!("point.row_violation={row_violation:e}");
    println!("point.bound_violation={bound_violation:e}");

    let rows = RowView::new(&lp);
    let mut p = Propagator::new(&lp, &rows);
    let mut rng = Lcg(seed);
    let mut violations: Vec<String> = Vec::new();
    let (mut tightened, mut checked) = (0u64, 0u64);
    let mut trail: Vec<(usize, f64, f64)> = Vec::new();
    for node in 0..=nodes {
        trail.clear();
        if node > 0 {
            for (j, &xj) in x.iter().enumerate() {
                let r = rng.below(100);
                if lp.is_integer(j) && r < 30 {
                    trail.push((j, xj, xj));
                } else if r < 45 {
                    let w = rng.below(4) as f64;
                    let (lo, hi) = if lp.is_integer(j) {
                        (xj - w, xj + w)
                    } else {
                        (
                            xj - w * xj.abs().max(1.0) / 4.0,
                            xj + w * xj.abs().max(1.0) / 4.0,
                        )
                    };
                    trail.push((j, lo.max(lp.col_lower[j]), hi.min(lp.col_upper[j])));
                }
            }
        }
        p.load(&trail);
        if node == 0 {
            p.seed_all_rows();
        } else {
            for &(j, _, _) in &trail {
                p.seed_column(j);
            }
        }
        checked += 1;
        let what = if node == 0 {
            "root".to_string()
        } else {
            format!("node {node}")
        };
        match p.propagate(&lp, TOL, u64::MAX) {
            Err(Infeasible) => violations.push(format!("{what}: declared infeasible")),
            Ok(()) => {
                tightened += u64::from(p.has_own());
                for (j, &xj) in x.iter().enumerate() {
                    let s = if lp.is_integer(j) {
                        0.0
                    } else {
                        TOL.feas * xj.abs().max(1.0)
                    };
                    if xj < p.lower()[j] - s || xj > p.upper()[j] + s {
                        violations.push(format!(
                            "{what}: column {} = {} cut off: [{}, {}]",
                            lp.col_names[j],
                            xj,
                            p.lower()[j],
                            p.upper()[j]
                        ));
                    }
                }
            }
        }
    }
    println!("boxes={checked}");
    println!("boxes.tightened={tightened}");
    println!("tightenings={}", p.nb.tightenings);
    println!("violations={}", violations.len());
    for v in violations.iter().take(20) {
        println!("{v}");
    }
    if violations.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
