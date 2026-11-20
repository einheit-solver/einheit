//! The interior-point counters `einheit lp --stats` prints: every `IpmReport` counter the docs list
//! as a `stats.ipm.*` key is on stdout when the IPM runs.

use std::path::PathBuf;
use std::process::Command;

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

fn ipm_stats(fixture: &str) -> String {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let out = Command::new(bin)
        .arg("lp")
        .arg(fixture_path(fixture))
        .arg("--stats")
        .arg("--set")
        .arg("lp.ipm.enabled=true")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "einheit lp failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
}

fn stat<'a>(stdout: &'a str, key: &str) -> &'a str {
    let prefix = format!("stats.{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(prefix.as_str()))
        .unwrap_or_else(|| panic!("stats.{key} missing from stdout:\n{stdout}"))
}

/// `regularized_pivots`, the most pivots one factorization replaced, is the one counter that shows
/// the factorization replacing pivots; `--stats` prints it beside the other factorization counters.
#[test]
fn stats_print_the_regularized_pivots() {
    let stdout = ipm_stats("afiro.mps");
    assert_eq!(stat(&stdout, "ipm.system"), "normal");
    stat(&stdout, "ipm.regularized_pivots")
        .parse::<usize>()
        .expect("stats.ipm.regularized_pivots is a count");
}
