//! `lp-einheit` CLI: parse an MPS file, solve its LP, and print a HiGHS-style report.
//!
//! Output is line-oriented and intentionally mirrors HiGHS so the benchmark harness
//! (`benchmarks/src/bench/solvers.py`) can parse it with the same regexes:
//!
//! ```text
//! Running lp-einheit 0.0.0
//! Model status: Optimal
//! Objective value: -464.7531428571
//! Simplex iterations: 42
//! ```

use std::process::ExitCode;

use lp_einheit::solution::Status;
use lp_einheit::{VERSION, mps, simplex};

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: lp-einheit <instance.mps>");
        return ExitCode::FAILURE;
    };

    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("lp-einheit: cannot read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };

    let lp = match mps::parse_mps(&text) {
        Ok(lp) => lp,
        Err(e) => {
            eprintln!("lp-einheit: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!("Running lp-einheit {VERSION}");
    let sol = simplex::solve(&lp, &simplex::Options::default());

    let status = match sol.status {
        Status::Optimal => "Optimal",
        Status::Infeasible => "Infeasible",
        Status::Unbounded => "Unbounded",
        Status::IterationLimit => "Iteration limit",
    };
    println!("Model status: {status}");
    if sol.status == Status::Optimal {
        println!("Objective value: {:.12}", sol.objective);
    }
    println!("Simplex iterations: {}", sol.iters);
    ExitCode::SUCCESS
}
