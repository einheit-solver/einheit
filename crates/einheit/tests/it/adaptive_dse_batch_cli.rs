//! **instance-adaptive DSE-recompute CLI plumbing** — the binary-level complement to the einheit-lp gate
//! (`adaptive_dse_batch_gate.rs`), same split as the pair: the unit gate proves the predictor
//! routes and preserves the optimum in-process; this test proves the flags reach the **binary**
//! and the routed decision surfaces on `stats.adaptive.dse_batch`:
//!
//!   * `lp.simplex.method.dual.pricing.steepest.recompute=auto --stats` → the key is present (0 or 1 — the route itself is the
//!     fitted tree's business, not this test's);
//!   * `--set lp.simplex.method.dual.pricing.steepest.recompute=auto --set lp.simplex.method.dual.pricing.steepest.recompute=per_row` → absent — an explicit knob pin always
//!     wins over the predictor (the precedence contract in the CLI docs).

use std::path::PathBuf;
use std::process::Command;

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

fn run_lp(extra: &[&str]) -> String {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let out = Command::new(bin)
        .arg("lp")
        .arg(fixture_path("afiro.mps"))
        .arg("--stats")
        .args(extra)
        .output()
        .expect("einheit lp runs");
    assert!(
        out.status.success(),
        "einheit lp failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("stdout is utf-8")
}

#[test]
fn predict_flag_surfaces_the_route_on_stats() {
    let stdout = run_lp(&[
        "--set",
        "lp.simplex.method.dual.pricing.steepest.recompute=auto",
    ]);
    assert!(
        stdout.contains("stats.adaptive.dse_batch="),
        "armed predictor must surface its route; stdout:\n{stdout}"
    );
}

#[test]
fn explicit_knob_pin_wins_over_the_predictor() {
    let stdout = run_lp(&[
        "--set",
        "lp.simplex.method.dual.pricing.steepest.recompute=auto",
        "--set",
        "lp.simplex.method.dual.pricing.steepest.recompute=per_row",
    ]);
    assert!(
        !stdout.contains("stats.adaptive.dse_batch="),
        "an explicit --set lp.simplex.method.dual.pricing.steepest.recompute=per_row must stand the predictor down; stdout:\n{stdout}"
    );
}

#[test]
fn no_predict_off_switch_cancels_the_flag() {
    // The off-switch is future gate wiring: after a default flip it is the ONLY way to reach the
    // A arm (default-flip-drift-trap-16), so its parse is pinned now, last-flag-wins.
    let stdout = run_lp(&[
        "--set",
        "lp.simplex.method.dual.pricing.steepest.recompute=auto",
        "--set",
        "lp.simplex.method.dual.pricing.steepest.recompute=batched",
    ]);
    assert!(
        !stdout.contains("stats.adaptive.dse_batch="),
        "--set lp.simplex.method.dual.pricing.steepest.recompute=batched must cancel a preceding --set lp.simplex.method.dual.pricing.steepest.recompute=auto; stdout:\n{stdout}"
    );
}
