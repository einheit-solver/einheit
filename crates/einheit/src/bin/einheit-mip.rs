//! The `einheit-mip` command line — branch and bound to a proven integer optimum.
//!
//! ```text
//! einheit-mip <instance.mps|instance.lp> [options]
//! ```
//!
//! The DEVELOPMENT binary. The shipped entry point is `einheit`, which runs the same search on a
//! model with integer columns (and on any model with `einheit mip`), behind its `mip` feature.
//! This binary runs the same code without `einheit`'s preview notice, and the benchmark harness
//! drives it by name.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("{}", einheit::mip::cli::usage("einheit-mip"));
        return if args.is_empty() {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        };
    }
    einheit::mip::cli::run(&args, None)
}
