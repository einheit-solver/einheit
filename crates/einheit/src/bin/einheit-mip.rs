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
    // The same stamp lines as `einheit --version`: the benchmark harness drives this binary by
    // name and reads its `profile:` line to refuse a build that is not the shipping profile.
    if args.len() == 1 && (args[0] == "--version" || args[0] == "-V") {
        println!(
            "einheit-mip {}\nbuild: {}\ncommit: {}\nprofile: {}",
            einheit::VERSION,
            einheit::BUILD,
            einheit::BUILD_COMMIT,
            einheit::BUILD_PROFILE
        );
        return ExitCode::SUCCESS;
    }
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
