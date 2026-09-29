//! Check the root cut loop's pool against a known feasible point of a real instance.
//!
//! A cut that removes an integer-feasible point is a wrong answer waiting to happen, and the
//! random batteries in `tests/root_cuts.rs` only see the model shapes their generator draws. This
//! runs the loop on a real instance and evaluates every pooled cut at a point known to be
//! feasible — any solver's solution file (`name value` per line; absent names are 0) — so a real
//! model's structure is in the check.
//!
//! ```text
//! cargo run --release -p einheit-mip --example root_cut_validity -- <instance.mps> <point.sol>
//! ```
//!
//! Prints one `key=value` line per fact; `violated=0` is the verdict.

use einheit_lp::{Driver, Options, PresolveMode, Status, mps, solve};
use einheit_mip::cuts::{RootCutParams, root_cut_loop};
use std::collections::HashMap;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: root_cut_validity <instance.mps> <point.sol>");
        return ExitCode::FAILURE;
    }
    let text = std::fs::read_to_string(&args[1]).expect("read the instance");
    let lp = mps::parse_mps(&text).expect("parse the instance");
    let mut value: HashMap<&str, f64> = HashMap::new();
    let sol = std::fs::read_to_string(&args[2]).expect("read the point");
    for line in sol.lines() {
        let mut it = line.split_whitespace();
        if let (Some(name), Some(v)) = (it.next(), it.next())
            && let Ok(v) = v.parse::<f64>()
        {
            value.insert(name, v);
        }
    }
    let x: Vec<f64> = lp
        .col_names
        .iter()
        .map(|n| value.get(n.as_str()).copied().unwrap_or(0.0))
        .collect();

    // The point itself: its objective and how feasible it is on the original model.
    let objective: f64 = lp.obj.iter().zip(&x).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset;
    let mut act = vec![0.0f64; lp.num_rows()];
    for (j, &v) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * v;
        }
    }
    let row_violation = (0..lp.num_rows())
        .map(|i| (lp.row_lower[i] - act[i]).max(act[i] - lp.row_upper[i]))
        .fold(0.0f64, f64::max);
    println!("point.objective={objective}");
    println!("point.row_violation={row_violation:e}");

    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let root = solve(&lp, &opts);
    if root.status != Status::Optimal {
        println!("root.status={:?}", root.status);
        return ExitCode::SUCCESS;
    }
    let run = root_cut_loop(&lp, &root, &opts, &RootCutParams::default(), None);
    println!("root.lp_bound={}", run.bound_before);
    println!("root.cut_bound={}", run.bound_after);
    println!("pool.cuts={}", run.pool.len());
    println!("pool.gmi={}", run.pool_gmi);
    println!("loop.rounds={}", run.rounds);
    // A cut counts as violated beyond the point's own feasibility noise, scaled by the cut.
    let mut violated = 0usize;
    let mut worst = f64::NEG_INFINITY;
    for cut in run.pool.cuts() {
        let v = cut.violation(&x);
        let scale = cut
            .coefs
            .iter()
            .zip(&cut.cols)
            .map(|(a, &j)| (a * x[j]).abs())
            .fold(cut.rhs.abs(), f64::max)
            .max(1.0);
        worst = worst.max(v / scale);
        if v > 1e-6 * scale {
            violated += 1;
        }
    }
    println!("pool.worst_relative_violation={worst:e}");
    println!("violated={violated}");
    ExitCode::SUCCESS
}
