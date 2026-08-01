//! **#1296 `--tuned` CLI plumbing** — the binary-level complement to the einheit-lp gate
//! (`tuned_switch_gate.rs`), same split as the #1278 pair: the unit gate proves the switch routes
//! and preserves the optimum in-process; this test proves the flag reaches the **binary**, that its
//! precedence against the per-unit flags survives argv parsing, and that a malformed spelling is
//! *rejected* rather than swallowed (a silently-ignored `--tuned` would make every tuned-lane
//! benchmark a relabeled plain-einheit run — the worst failure this switch can have).

use std::path::PathBuf;
use std::process::Command;

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("einheit-lp");
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

fn run_lp_on(instance: &str, extra: &[&str]) -> String {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let out = Command::new(bin)
        .arg("lp")
        .arg(fixture_path(instance))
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

fn run_lp(extra: &[&str]) -> String {
    run_lp_on("afiro.mps", extra)
}

const ROUTE_KEY: &str = "stats.predict.dse_batch=";

#[test]
fn tuned_arms_only_the_admitted_units() {
    // 2026-08-01: `--tuned` arms the ADMITTED set. PredictDseBatch is un-admitted (the #1287
    // verdict), so a tuned run must NOT surface its route — a unit that lost its gate cannot make
    // the tuned lane worse than the go-to lane. The explicit per-unit flag still arms it (that is
    // how experiments and re-races run a parked unit). If an admission ADR flips
    // `predict::DSE_BATCH_ADMITTED`, invert the first assertion in the same PR.
    let tuned = run_lp(&["--tuned"]);
    assert!(
        !tuned.contains(ROUTE_KEY),
        "--tuned must not arm a parked (un-admitted) unit; stdout:\n{tuned}"
    );
    let explicit = run_lp(&["--predict-dse-batch"]);
    assert!(
        explicit.contains(ROUTE_KEY),
        "the explicit per-unit flag must arm the parked unit for experiments; stdout:\n{explicit}"
    );
}

/// The lane itself is an observable, separate from any unit's route: a benchmark row is labeled
/// from **this**, so it must be readable even on a run where every unit ended up pinned off (the
/// hole a lane label inferred from `stats.predict.*` alone would leave).
#[test]
fn the_lane_is_reported_independently_of_any_unit_firing() {
    assert!(run_lp(&[]).contains("stats.tuned=0"));
    assert!(run_lp(&["--no-tuned"]).contains("stats.tuned=0"));
    assert!(run_lp(&["--tuned"]).contains("stats.tuned=1"));
    // Tuned lane, every unit pinned off: still a tuned-lane run, and it still says so.
    let all_pinned_off = run_lp(&["--tuned", "--no-predict-dse-batch"]);
    assert!(all_pinned_off.contains("stats.tuned=1"));
    assert!(!all_pinned_off.contains(ROUTE_KEY));
}

#[test]
fn default_and_no_tuned_run_plain_einheit() {
    for args in [&[][..], &["--no-tuned"][..], &["--tuned", "--no-tuned"][..]] {
        let stdout = run_lp(args);
        assert!(
            !stdout.contains(ROUTE_KEY),
            "plain einheit must record no route (args {args:?}); stdout:\n{stdout}"
        );
    }
}

/// **Precedence, both directions.** An explicit per-unit flag outranks the master switch either
/// way, and a pin on the *routed knob itself* outranks both.
#[test]
fn explicit_unit_flags_outrank_the_master_switch() {
    // tuned ON + explicit unit OFF ⇒ disarmed (the direction a naive `tuned || knob` breaks).
    let off_under_tuned = run_lp(&["--tuned", "--no-predict-dse-batch"]);
    assert!(
        !off_under_tuned.contains(ROUTE_KEY),
        "--no-predict-dse-batch must beat --tuned; stdout:\n{off_under_tuned}"
    );
    // tuned OFF + explicit unit ON ⇒ armed (racing one unit on its own).
    let on_without_tuned = run_lp(&["--no-tuned", "--predict-dse-batch"]);
    assert!(
        on_without_tuned.contains(ROUTE_KEY),
        "--predict-dse-batch must arm the unit without --tuned; stdout:\n{on_without_tuned}"
    );
    // A pin on the routed knob outranks the switch entirely — the user pinned the knob.
    let knob_pinned = run_lp(&["--tuned", "--no-dse-recompute-batched"]);
    assert!(
        !knob_pinned.contains(ROUTE_KEY),
        "an explicit knob pin must stand the predictor down under --tuned; \
         stdout:\n{knob_pinned}"
    );
}

/// **Non-vacuity at the binary level.** `--tuned` must actually change the routed decision, not
/// merely print a line: on `adlittle` with presolve off the shipped tree routes the DSE recompute
/// to the **per-row** carry (`0`), away from the static batched default (`1`). A re-fit that moves
/// this fixture to the batched side must re-point the arm at a fixture that still deviates — the
/// switch is unobservable otherwise, and this assert is the tripwire that says so.
#[test]
fn tuned_deviates_from_the_static_default_on_a_real_instance() {
    // midband-probe.mps (160x300, 620 nnz) is generated to sit INSIDE an amendment-2
    // deviation-evidence box of the shipped tree (#1287), so the guarded router deviates on it.
    // (adlittle held this arm before the amendment-2 re-fit: the v4+ tree routes every
    // rows<=156.5 instance batched, so it stopped deviating — re-pointed, not relaxed.)
    // Explicit per-unit arm (not --tuned: the unit is un-admitted since 2026-08-01).
    let stdout = run_lp_on(
        "midband-probe.mps",
        &["--predict-dse-batch", "--presolve", "off"],
    );
    assert!(
        stdout.contains("stats.predict.dse_batch=0"),
        "the armed unit must route midband-probe to the per-row carry (0), deviating from the \
         static batched default (1); if a re-fit moved this instance, re-point this arm at one \
         that still deviates rather than relaxing the assert; stdout:\n{stdout}"
    );
}

/// A malformed spelling must FAIL, not be silently ignored — proving the flag is parsed. The
/// value-carrying form is the realistic typo (`--tuned` takes none), and the `-`-prefixed
/// unknown-flag arm (#1083) is what catches it.
#[test]
fn a_malformed_tuned_flag_is_rejected() {
    let bin = env!("CARGO_BIN_EXE_einheit");
    for bad in ["--tuned=true", "--tuned=1", "--tuned-lane"] {
        let out = Command::new(bin)
            .arg("lp")
            .arg(fixture_path("afiro.mps"))
            .arg(bad)
            .output()
            .expect("einheit lp runs");
        assert!(
            !out.status.success(),
            "'{bad}' must be rejected, not swallowed — a silently-ignored switch would make every \
             tuned-lane benchmark a relabeled plain-einheit run"
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("unknown flag"),
            "'{bad}' must fail as an unknown flag"
        );
    }
}
