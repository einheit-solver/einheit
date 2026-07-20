//! The `einheit` binary — the project's one command-line entrypoint, for LP and MILP alike.
//!
//! Everything lives in the umbrella crate's `cli` module; this is the process shell.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    einheit::cli::run(&args)
}
