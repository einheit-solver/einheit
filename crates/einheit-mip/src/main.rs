//! The `einheit-mip` command line — branch and bound to a proven integer optimum.
//!
//! ```text
//! einheit-mip <instance.mps|instance.lp> [options]
//! ```
//!
//! A DEVELOPMENT binary. The MILP engine is early, and this crate is `publish = false` while it
//! stays that way — which is precisely why it owns its own entry point rather than living inside
//! the `einheit` umbrella: a crate cannot be published while it depends on one that is not, and
//! optional dependencies are no escape (crates.io rejects those too). Unwiring the two is what
//! lets the LP side ship on its own schedule.
//!
//! `einheit` solves the continuous relaxation. Hand it an integer model and it says to come here.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!("{}", einheit_mip::cli::USAGE);
        return if args.is_empty() {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        };
    }
    einheit_mip::cli::run(&args, None)
}
