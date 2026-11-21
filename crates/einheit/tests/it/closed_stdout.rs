//! `einheit` with its stdout closed early (`einheit lp model.mps --solution | head`) exits the way
//! a C tool does on `SIGPIPE`, with status 141 and nothing on stderr, instead of panicking. Every
//! subcommand that writes to stdout is driven: `lp`, `mip`, the auto-detecting form and `config`.

use std::path::PathBuf;
use std::process::{Command, Stdio};

fn fixture(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

/// Runs `einheit` with `args` and a stdout whose reader is already gone, so the first write to
/// stdout fails with `EPIPE` whatever the timing.
fn run_with_closed_stdout(args: &[String]) -> (Option<i32>, String) {
    let (reader, writer) = std::io::pipe().expect("a pipe");
    drop(reader);
    let out = Command::new(env!("CARGO_BIN_EXE_einheit"))
        .args(args)
        .stdout(Stdio::from(writer))
        .stderr(Stdio::piped())
        .output()
        .expect("einheit runs");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn assert_quiet_exit(args: &[String]) {
    let (code, stderr) = run_with_closed_stdout(args);
    assert!(
        !stderr.contains("panicked"),
        "{args:?}: the closed pipe panicked:\n{stderr}"
    );
    assert_eq!(code, Some(141), "{args:?}: stderr:\n{stderr}");
}

#[test]
fn a_closed_stdout_ends_the_run_without_a_panic() {
    let afiro = fixture("afiro.mps");
    for extra in [&[][..], &["--solution", "--stats"][..]] {
        let mut args = vec!["lp".to_owned(), afiro.clone()];
        args.extend(extra.iter().map(|a| (*a).to_owned()));
        assert_quiet_exit(&args);
    }
}

#[test]
fn a_closed_stdout_ends_einheit_config_without_a_panic() {
    assert_quiet_exit(&["config".to_owned()]);
}

#[cfg(feature = "mip")]
#[test]
fn a_closed_stdout_ends_a_mip_solve_without_a_panic() {
    let model = fixture("cut-round-cutoff-infeasible.mps");
    for sub in [&["mip"][..], &[][..]] {
        let mut args: Vec<String> = sub.iter().map(|a| (*a).to_owned()).collect();
        args.extend([model.clone(), "--solution".to_owned(), "--stats".to_owned()]);
        assert_quiet_exit(&args);
    }
}
