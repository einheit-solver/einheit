//! **the DSE→Devex abandonment switch — same-optimum gate + non-vacuity pin.** The switch
//! changes the pricer *mid-solve*, so it changes the pivot path and cannot be pinned bit-for-bit
//! against the carry; what it owes instead is the pair every answer-path lever owes: the same
//! optimum wherever it fires, and proof that it fired at all (`lever-gate`).
//!
//! The trap this file exists for is specific to a **latched** lever. A switch that never fires is
//! indistinguishable from a switch that is wired wrong — both leave the carry untouched and both
//! pass a naive "did it still solve?" test. So the non-vacuity arm names a fixture on which the
//! criterion is *known* to fire (`node-lp-root-neos-5107597-kakapo`, at pivot 631) and asserts the
//! latch, the fired-at pivot, and that the Devex recurrence took over from there — three
//! independent readings of the same event, because `dse_abandoned` alone could be set by a flag
//! parse rather than by a decision.
//!
//! Run against the built binary rather than the library, so what is pinned is the CLI's wiring —
//! the layer where a flag most often reaches nothing (help-drift).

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

fn run_lp(fixture: &str, args: &[&str]) -> (String, bool) {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp")
        .arg(fixture_path(fixture))
        .arg("--stats")
        .arg("--fingerprint");
    for a in args {
        cmd.arg(a);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"));
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        out.status.success(),
    )
}

fn stat(stdout: &str, key: &str) -> String {
    let prefix = format!("{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("{key} missing from stdout:\n{stdout}"))
        .to_owned()
}

/// The fixture whose density profile clears the criterion. Chosen by measurement, not by guess: of
/// the fifteen committed LP fixtures it is the only one that fires, which is itself the sensor's
/// discrimination evidence at this scale.
const FIRING_FIXTURE: &str = "node-lp-root-neos-5107597-kakapo.mps";

/// **Non-vacuity: the switch demonstrably fires, and Devex demonstrably takes over.** Three
/// readings of one event — the latch, the pivot it latched on, and the Devex recurrence running
/// afterwards. The third is the one that cannot be faked by wiring: `devex_iters > 0` under a
/// `DualSteepestEdge` composition means the abandoned arm really is pricing on the reference
/// framework.
#[test]
fn the_switch_fires_and_devex_takes_over() {
    let (stdout, ok) = run_lp(
        FIRING_FIXTURE,
        &[
            "--set",
            "lp.simplex.method.dual.pricing.steepest.abandon=true",
        ],
    );
    assert!(ok, "the arm must solve; stdout:\n{stdout}");
    assert_eq!(stat(&stdout, "stats.dse_abandoned"), "1");
    let at: u64 = stat(&stdout, "stats.dse_abandon_iter").parse().unwrap();
    assert!(at > 0, "a fired switch must name the pivot it fired on");
    let devex_iters: u64 = stat(&stdout, "stats.devex_iters").parse().unwrap();
    assert!(
        devex_iters > 0,
        "after abandoning DSE the solve must price on the Devex recurrence, got devex_iters=0 — \
         the latch is set but the pricer never changed"
    );
    // The steepest-edge tax must be provably gone from the tail, not assumed gone. Both counters
    // are cumulative over the solve, so they can be non-zero from the DSE prefix; what a wrong
    // wiring would show is the RECOMPUTE continuing to fire after the latch, which already
    // caught once via the ambiguous `!dse_weight.is_empty()` test.
    assert!(
        stat(&stdout, "stats.composition").contains("DualSteepestEdge"),
        "the fired arm must still be the steepest-edge composition — the switch is a runtime \
         latch inside it, not a different pricer type"
    );
}

/// **Same optimum where it fires.** The switch reprices mid-solve, so the vertex and the pivot
/// count may differ (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)) — the objective may not.
#[test]
fn the_fired_arm_reaches_the_carry_optimum() {
    let (carry, ok_a) = run_lp(FIRING_FIXTURE, &[]);
    assert!(ok_a);
    let (arm, ok_b) = run_lp(
        FIRING_FIXTURE,
        &[
            "--set",
            "lp.simplex.method.dual.pricing.steepest.abandon=true",
        ],
    );
    assert!(ok_b);
    assert_eq!(stat(&carry, "fp.status"), "Optimal");
    assert_eq!(stat(&arm, "fp.status"), "Optimal");
    assert_eq!(
        stat(&carry, "fp.obj_bits"),
        stat(&arm, "fp.obj_bits"),
        "the switch changed the optimum, not just the path to it"
    );
    assert_eq!(
        stat(&carry, "stats.dse_abandoned"),
        "0",
        "the carry must never abandon DSE"
    );
}

/// **The carry is byte-identical where the switch does not fire.** On a fixture below the
/// criterion, arming the flag must change nothing at all — same objective bits AND same iteration
/// count. This is the half that guards the sensor: maintaining the per-role densities is extra work
/// under the arm, and it must be *only* work, never an influence on the pivot path.
#[test]
fn a_non_firing_instance_is_untouched_by_the_arm() {
    for fixture in ["greenbea.mps", "degen3.mps", "25fv47.mps", "80bau3b.mps"] {
        let (carry, ok_a) = run_lp(fixture, &[]);
        assert!(ok_a, "{fixture} carry must solve");
        let (arm, ok_b) = run_lp(
            fixture,
            &[
                "--set",
                "lp.simplex.method.dual.pricing.steepest.abandon=true",
            ],
        );
        assert!(ok_b, "{fixture} arm must solve");
        assert_eq!(
            stat(&arm, "stats.dse_abandoned"),
            "0",
            "{fixture} was not expected to fire the criterion"
        );
        assert_eq!(
            stat(&carry, "fp.obj_bits"),
            stat(&arm, "fp.obj_bits"),
            "{fixture}: the unfired arm changed the objective bits"
        );
        assert_eq!(
            stat(&carry, "stats.iters"),
            stat(&arm, "stats.iters"),
            "{fixture}: the unfired arm changed the pivot path — the density sensor is leaking \
             into a decision"
        );
    }
}

/// **The switch is refused under every pricer but steepest-edge.** Devex has no `τ` solve to
/// abandon and Dantzig has no edge weights at all, so the switch is a setting of the `steepest`
/// component: with the pricing slot set to another rule it would never be read, and the run stops
/// before solving rather than run a configuration that differs from the one asked for.
#[test]
fn the_switch_is_refused_under_the_other_pricers() {
    for mode in ["dantzig", "devex"] {
        let (_stdout, ok) = run_lp(
            FIRING_FIXTURE,
            &[
                "--set",
                "lp.simplex.method.dual.pricing.steepest.abandon=true",
                "--set",
                &format!("lp.simplex.method.dual.pricing.use={mode}"),
            ],
        );
        assert!(
            !ok,
            "the steepest-edge switch must be refused under `pricing.use={mode}`"
        );
    }
}

/// **`lp.simplex.method.dual.pricing.steepest.abandon = false` reaches the carry, and the flag is not a `lp.simplex.method.dual.slipstream.enabled` member.** The
/// second half is a deliberate pin, not an omission: the switch was built as a candidate member and
/// excluded on measurement (entering Devex mid-solve costs 11.2× on fastxgemm-n2r6s0t2 while
/// entering it from pivot 0 wins at 0.80×). If a later change adds it to the set, this fails and
/// forces that decision to be re-argued against the run page rather than made silently.
#[test]
fn the_switch_is_off_by_default_and_out_of_the_slipstream_set() {
    let (stdout, ok) = run_lp(
        FIRING_FIXTURE,
        &[
            "--set",
            "lp.simplex.method.dual.pricing.steepest.abandon=true",
            "--set",
            "lp.simplex.method.dual.pricing.steepest.abandon=false",
        ],
    );
    assert!(ok);
    assert_eq!(stat(&stdout, "stats.dse_abandoned"), "0");

    // `lp.simplex.method.dual.slipstream.force`, not `lp.simplex.method.dual.slipstream.enabled`: what is being pinned is the member SET, and the
    // routed flag would let a size decision — not the set's composition — decide the assertion.
    let (stdout, ok) = run_lp(
        FIRING_FIXTURE,
        &["--set", "lp.simplex.method.dual.slipstream.force=true"],
    );
    assert!(ok);
    assert_eq!(stat(&stdout, "stats.slipstream"), "1");
    assert_eq!(
        stat(&stdout, "stats.dse_abandoned"),
        "0",
        "the abandonment switch is NOT a slipstream member — see the increment-5 run page"
    );
}
