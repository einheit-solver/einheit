//! **increment 4 — the dual Devex pricer must be selectable, correct, and demonstrably firing.**
//!
//! A pricer is the easiest kind of lever to fake: it changes only *which* eligible row leaves, so a
//! build where the new rule never runs still solves every instance to the right answer and passes any
//! same-optimum check. The counter, not the answer, is what proves it ran — `stats.devex_iters` is
//! `0` under every other edge-weight mode and equals the number of priced pivots under this one, so
//! the pair `devex > 0 && carry == 0` is the non-vacuity arm (`lever-gate`).
//!
//! The other half is the carry: `lp.simplex.method.dual.pricing.use = "devex"` is default-off, and a run that does not ask for
//! it must be indistinguishable from before the pricer existed — same composition, no Devex state, no
//! Devex counters.
//!
//! Wall behaviour is deliberately NOT asserted here. This increment's evidence is correctness plus
//! iteration counts; the wall verdict belongs to the configuration race that composes the arm.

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

/// Solve `instance` with the given extra args and return `(stdout, stderr, success)`.
fn run_lp(instance: &str, args: &[&str]) -> (String, String, bool) {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp").arg(fixture_path(instance)).arg("--stats");
    for a in args {
        cmd.arg(a);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"));
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.success(),
    )
}

fn stat(stdout: &str, key: &str) -> String {
    let prefix = format!("stats.{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("stats.{key} missing from stdout:\n{stdout}"))
        .to_owned()
}

fn stat_u64(stdout: &str, key: &str) -> u64 {
    stat(stdout, key)
        .parse()
        .unwrap_or_else(|e| panic!("stats.{key} is not a u64: {e}"))
}

fn objective(stdout: &str) -> f64 {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("Objective value: "))
        .unwrap_or_else(|| panic!("no objective in stdout:\n{stdout}"))
        .trim()
        .parse()
        .expect("objective parses")
}

/// Solve `instance` under `mode`, insisting on Optimal, and return `(objective, iters, devex_iters,
/// devex_resets)`.
fn solved(instance: &str, mode: &str) -> (f64, u64, u64, u64) {
    let (stdout, stderr, ok) = run_lp(
        instance,
        &[
            "--set",
            &format!("lp.simplex.method.dual.pricing.use={mode}"),
        ],
    );
    assert!(
        ok,
        "{instance} under --set lp.simplex.method.dual.pricing.use={mode} failed:\n{stderr}"
    );
    assert!(
        stdout.contains("Model status: Optimal"),
        "{instance} under --set lp.simplex.method.dual.pricing.use={mode} did not reach Optimal:\n{stdout}"
    );
    (
        objective(&stdout),
        stat_u64(&stdout, "iters"),
        stat_u64(&stdout, "devex_iters"),
        stat_u64(&stdout, "devex_resets"),
    )
}

/// The three pricers may take different pivot paths, but they may not disagree about the optimum —
/// that is the whole contract a leaving rule operates under (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Relative tolerance,
/// because they reach the vertex by different routes and accumulate different round-off.
#[test]
fn devex_reaches_the_same_optimum_as_the_carry() {
    for instance in ["afiro.mps", "adlittle.mps"] {
        let (dantzig, ..) = solved(instance, "dantzig");
        let (steepest, ..) = solved(instance, "steepest");
        let (devex, ..) = solved(instance, "devex");
        let scale = steepest.abs().max(1.0);
        assert!(
            (devex - steepest).abs() / scale < 1e-9,
            "{instance}: devex {devex} disagrees with the steepest-edge carry {steepest}"
        );
        assert!(
            (devex - dantzig).abs() / scale < 1e-9,
            "{instance}: devex {devex} disagrees with the Dantzig oracle {dantzig}"
        );
    }
}

/// **Non-vacuity.** `lp.simplex.method.dual.pricing.use = "devex"` must actually price with the new rule, and no other mode may
/// touch it. Without this the same-optimum test above passes on a build where Devex is dead code.
#[test]
fn devex_fires_only_under_its_own_flag() {
    let (_, iters, devex_iters, _) = solved("adlittle.mps", "devex");
    assert!(
        devex_iters > 0,
        "the Devex recurrence never ran under --set lp.simplex.method.dual.pricing.use=devex (devex_iters == 0)"
    );
    assert!(
        devex_iters <= iters,
        "devex_iters {devex_iters} exceeds the pivot count {iters} — the counter is not per-pivot"
    );
    for carry in ["dantzig", "steepest"] {
        let (_, _, devex_iters, devex_resets) = solved("adlittle.mps", carry);
        assert_eq!(
            devex_iters, 0,
            "--set lp.simplex.method.dual.pricing.use={carry} ran the Devex recurrence ({devex_iters} updates)"
        );
        assert_eq!(
            devex_resets, 0,
            "--set lp.simplex.method.dual.pricing.use={carry} rebuilt a Devex framework ({devex_resets} resets)"
        );
    }
}

/// **Devex pays none of the steepest-edge tax, and the counters must say so.** The whole reason a
/// DSE-affordability switch can fall back here is that the exact-norm machinery stops running — the
/// selection-time re-chooses and the exact `m`-BTRAN recomputes. Both counters have to read zero.
///
/// This is not a formality: those counters live behind `!dse_weight.is_empty()` tests, and Devex owns
/// a weight vector of its own, so a missing const gate lets them bump on work that never happened.
/// The switch increment is measured on exactly these numbers, so a diagnostics-only lie here would
/// corrupt the decision it feeds.
#[test]
fn devex_runs_none_of_the_steepest_edge_machinery() {
    // Both sides of the `DSE_SUSTAIN_MIN_ROWS` bar: below it the refactorize-time recompute path is
    // live, above it sustain suppresses it, and the two reach the counters differently.
    for instance in ["afiro.mps", "adlittle.mps", "25fv47.mps"] {
        let (stdout, _, ok) = run_lp(
            instance,
            &["--set", "lp.simplex.method.dual.pricing.use=devex"],
        );
        assert!(ok, "{instance} must solve under devex");
        assert_eq!(
            stat_u64(&stdout, "dse_recomputes"),
            0,
            "{instance}: devex reported exact DSE weight recomputes, but it maintains no edge norms \
             to recompute — the counter is bumping on a no-op"
        );
        assert_eq!(
            stat_u64(&stdout, "dse_rechooses"),
            0,
            "{instance}: devex reported DSE write-back re-chooses, but its weights are reference \
             bounds and are never validated against ρᵀρ"
        );
    }
}

/// **The framework restarts, and that is the mechanism working — not a fault.** Devex has no repair
/// path: the only thing keeping its weights honest is throwing the framework away when the maintained
/// pivotal weight drifts past the accuracy bound. On a model with any real structure that must happen
/// at least once, or the accuracy test is inert and the weights are unanchored.
#[test]
fn the_devex_framework_restarts_when_its_weights_drift() {
    let (_, _, devex_iters, resets) = solved("adlittle.mps", "devex");
    assert!(
        resets > 0,
        "no Devex framework restart on adlittle over {devex_iters} priced pivots — the accuracy \
         bound never fired, so the weights are never re-anchored"
    );
}

/// **The cheap middle.** Devex buys most of what a weighted rule buys: it must beat the raw-violation
/// Dantzig rule on pivots, or there is no reason to maintain weights at all. Observed on adlittle at
/// the time of writing: dantzig 126, steepest 90, devex 70. The bar asserted is only the Dantzig
/// comparison — the steepest-edge relation varies by instance (Devex wins adlittle and 80bau3b, loses
/// degen3 and greenbea) and is a race question, not a correctness one.
#[test]
fn devex_prices_better_than_raw_violation() {
    let (_, dantzig_iters, ..) = solved("adlittle.mps", "dantzig");
    let (_, devex_iters, ..) = solved("adlittle.mps", "devex");
    assert!(
        devex_iters < dantzig_iters,
        "devex took {devex_iters} pivots vs Dantzig's {dantzig_iters} — a weighted rule that does \
         not cut pivots against the unweighted one is not pricing"
    );
}

/// **The carry is untouched.** A default run still composes the steepest-edge pricer and carries no
/// Devex state whatsoever — the guarantee that makes this increment default-off in fact and not just
/// in intent.
#[test]
fn the_default_run_is_still_steepest_edge() {
    let (stdout, stderr, ok) = run_lp("adlittle.mps", &[]);
    assert!(ok, "the default run must solve; stderr:\n{stderr}");
    let composition = stat(&stdout, "composition");
    assert!(
        composition.contains("DualSteepestEdge"),
        "the default composition is no longer steepest-edge: {composition}"
    );
    assert!(
        !composition.contains("DualDevex"),
        "the default composition picked up the Devex pricer: {composition}"
    );
    assert_eq!(stat_u64(&stdout, "devex_iters"), 0);
    assert_eq!(stat_u64(&stdout, "devex_resets"), 0);
}

/// An unknown edge-weight value must be rejected with a message naming every accepted value — the
/// help-drift discipline, checked against the binary rather than the doc comment.
#[test]
fn the_edge_weight_flag_lists_devex_when_it_rejects() {
    let (_, stderr, ok) = run_lp(
        "afiro.mps",
        &["--set", "lp.simplex.method.dual.pricing.use=nonsense"],
    );
    assert!(!ok, "an unknown edge-weight value must fail the run");
    assert!(
        stderr.contains("wants one of: dantzig, steepest, devex"),
        "the rejection message must name every accepted value; got:\n{stderr}"
    );
}
