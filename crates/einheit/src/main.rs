//! The `einheit` binary — the project's one command-line entrypoint, for LP and MILP alike.
//!
//! Everything lives in the umbrella crate's `cli` module; this is the process shell.

use std::io::Write;
use std::process::ExitCode;

/// The exit status a C tool has when a closed pipe ends it: 128 plus `SIGPIPE` (13).
const CLOSED_STDOUT_EXIT: i32 = 141;

fn main() -> ExitCode {
    exit_quietly_on_closed_stdout();
    let args: Vec<String> = std::env::args().skip(1).collect();
    einheit::cli::run(&args)
}

/// Ends the process with status 141 and no message when stdout's reader has gone away
/// (`einheit lp model.mps --solution | head`), the way `SIGPIPE` ends a C tool.
///
/// Rust ignores `SIGPIPE`, so a closed pipe reaches the program as an `EPIPE` write error, and
/// `println!` panics on it. The hook passes every other panic to the default hook. It tells a
/// closed pipe from any other failed write to stdout (a full disk under a redirect, which must
/// still be reported) by writing to stdout once more and reading the error's kind.
fn exit_quietly_on_closed_stdout() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let message = info
            .payload()
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| info.payload().downcast_ref::<&str>().copied());
        if message.is_some_and(|m| m.starts_with("failed printing to stdout"))
            && std::io::stdout()
                .write_all(b"\n")
                .and_then(|()| std::io::stdout().flush())
                .is_err_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe)
        {
            std::process::exit(CLOSED_STDOUT_EXIT);
        }
        default_hook(info);
    }));
}
