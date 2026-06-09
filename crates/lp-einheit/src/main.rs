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
//!
//! Usage: `lp-einheit <instance.mps> [--pricer devex|dantzig]`. The pricer flag selects the
//! entering-variable rule (ADR 0002, pricing); it defaults to `devex`, the shipped default
//! ([`simplex::solve`]). It exists so the benchmark harness can run a Devex-vs-Dantzig study
//! over the same instances without recompiling.

use std::process::ExitCode;

use lp_einheit::solution::Status;
use lp_einheit::{Dantzig, Devex, SparseLu, VERSION, mps, simplex};

fn main() -> ExitCode {
    let mut path = None;
    let mut pricer = "devex";
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pricer" => {
                let Some(value) = args.next() else {
                    eprintln!("lp-einheit: --pricer needs a value (devex|dantzig)");
                    return ExitCode::FAILURE;
                };
                pricer = match value.as_str() {
                    "devex" => "devex",
                    "dantzig" => "dantzig",
                    other => {
                        eprintln!("lp-einheit: unknown pricer '{other}' (want devex|dantzig)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            _ if path.is_none() => path = Some(arg),
            other => {
                eprintln!("lp-einheit: unexpected argument '{other}'");
                return ExitCode::FAILURE;
            }
        }
    }
    let Some(path) = path else {
        eprintln!("usage: lp-einheit <instance.mps> [--pricer devex|dantzig]");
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
    let opts = simplex::Options::default();
    // Both pricers run on the default sparse-LU basis (ADR 0002); only the entering rule varies.
    let sol = match pricer {
        "dantzig" => simplex::solve_with_pricing(&lp, &opts, SparseLu::new(lp.num_rows()), Dantzig),
        _ => simplex::solve_with_pricing(&lp, &opts, SparseLu::new(lp.num_rows()), Devex::new()),
    };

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
