//! `einheit` with its stdout closed early (`einheit lp model.mps --solution | head`) exits the way
//! a C tool does on `SIGPIPE`, with status 141 and nothing on stderr, instead of panicking.

use std::path::PathBuf;
use std::process::{Command, Stdio};

/// Runs `einheit lp afiro.mps` with `args` and a stdout whose reader is already gone, so the first
/// write to stdout fails with `EPIPE` whatever the timing.
fn run_with_closed_stdout(args: &[&str]) -> (Option<i32>, String) {
    let afiro = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/afiro.mps");
    let (reader, writer) = std::io::pipe().expect("a pipe");
    drop(reader);
    let out = Command::new(env!("CARGO_BIN_EXE_einheit"))
        .arg("lp")
        .arg(afiro)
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

#[test]
fn a_closed_stdout_ends_the_run_without_a_panic() {
    for args in [&[][..], &["--solution", "--stats"][..]] {
        let (code, stderr) = run_with_closed_stdout(args);
        assert!(
            !stderr.contains("panicked"),
            "{args:?}: the closed pipe panicked:\n{stderr}"
        );
        assert_eq!(code, Some(141), "{args:?}: stderr:\n{stderr}");
    }
}
