//! **The batched DSE-recompute FIRING CANARY — binary-level non-vacuity for the flip.**
//!
//! The unit-level correctness gate ([`dse_recompute_batched_gate`](../dse_recompute_batched_gate.rs))
//! proves the blocked B⁻ᵀ kernel *computes the right norms* and *fires at the unit level*
//! (`btran_row_norms` returns `true` when armed). But it arms the lever by toggling the
//! [`SparseLu`](einheit_lp::basis::SparseLu) cell directly in-process — so it **cannot** prove the
//! three things the flip actually depends on:
//!
//!   1. that the setting (`lp.simplex.method.dual.pricing.steepest.recompute_batched`, both values) is **plumbed
//!      through to the timed release binary** (a lever that never reaches the binary the ABBA times
//!      is a silent no-op — a false win), and
//!   2. that the batched path **fires inside a full CLI solve** (not just a hand-built unit call), and
//!   3. that the **shipped default** (no flag) is now the batched kernel — the Sprint-ON flip took
//!      (default-flip-drift-trap-16: a no-flag binary IS the new default).
//!
//! This canary closes exactly that gap. It runs the actual `einheit lp` binary and reads the
//! **ungated** public `stats.dse_batched_recomputes` counter (present on the *default* build under
//! `--stats`, so there is zero inference gap to the timed binary). The counter is a genuine
//! **guard-only discriminator** — incremented (`dse.rs`) only on the batched-kernel branch, so:
//!
//!   * **default** (no flag) and **ON** (`lp.simplex.method.dual.pricing.steepest.recompute_batched`): `dse_batched_recomputes > 0` —
//!     the batched kernel serviced ≥1 weight-rot recompute in the real solve.
//!   * **OFF** (`lp.simplex.method.dual.pricing.steepest.recompute_batched = false`): `dse_batched_recomputes == 0` — the per-row carry
//!     serviced every recompute — **and** `dse_recomputes > 0`, so the zero is **non-vacuous** (the
//!     recompute genuinely fired; the batched kernel simply did not service it).
//!
//! We assert only `> 0` / `== 0`, **never a specific count**: `dse_recomputes` legitimately differs
//! across arms (25fv47: 30 OFF vs 32 ON) under the ≤1-ulp path drift the batched kernel introduces —
//! asserting equality would bake in the run-to-run nondeterminism REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) explicitly rejects.
//! This is the "non-vacuity on the timed binary" complement to the unit gate; the same-optimum
//! guarantee is the sibling gate's job ([`dse_recompute_batched_gate::same_optimum_fast_netlib`]).

use std::path::PathBuf;
use std::process::Command;

/// Filesystem path to a fixture under `einheit-lp/tests/fixtures/` — the subprocess needs the path,
/// whereas the shared `common::fixture` helper returns the file *contents*. The canary lives beside
/// the `einheit` binary (— the CLI moved here when the two binaries were unified) while the
/// fixtures stay with the LP crate that owns them.
fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("einheit-lp");
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

/// Which batched-recompute arm to drive the CLI into.
#[derive(Clone, Copy)]
enum Arm {
    /// No flag — exercise the **shipped default** (batched-ON since the flip).
    Default,
    /// Explicit `lp.simplex.method.dual.pricing.steepest.recompute_batched` (re-affirms the default; keeps ABBA arms symmetric).
    On,
    /// Explicit `lp.simplex.method.dual.pricing.steepest.recompute_batched = false` — the per-row carry off-switch.
    Off,
}

/// The `--stats` counters a solve reports, parsed off the real binary's stdout.
struct Stats {
    recomputes: u64,
    batched_recomputes: u64,
    optimal: bool,
}

/// Run the built `einheit` binary's `lp` subcommand on `fixture` with `--stats` under `arm`,
/// returning the parsed counters. `CARGO_BIN_EXE_einheit` is the exact binary cargo built for this
/// test run — the point of the canary is to exercise the CLI arg path end-to-end, not an in-process
/// toggle. `pins` are passed to every arm alike: the composition the tier needs, never the lever.
fn run_stats(fixture: &str, arm: Arm, pins: &[&str]) -> Stats {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp")
        .arg(fixture_path(fixture))
        .arg("--stats")
        .args(pins);
    match arm {
        Arm::Default => {}
        Arm::On => {
            cmd.arg("--set")
                .arg("lp.simplex.method.dual.pricing.steepest.recompute_batched=true");
        }
        Arm::Off => {
            cmd.arg("--set")
                .arg("lp.simplex.method.dual.pricing.steepest.recompute_batched=false");
        }
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin} on {fixture}: {e}"));
    assert!(
        out.status.success(),
        "{fixture}: binary exited non-zero\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);

    let mut recomputes = None;
    let mut batched_recomputes = None;
    let mut optimal = false;
    for line in stdout.lines() {
        if let Some(v) = line.strip_prefix("stats.dse_batched_recomputes=") {
            batched_recomputes = Some(v.trim().parse::<u64>().expect("u64 counter"));
        } else if let Some(v) = line.strip_prefix("stats.dse_recomputes=") {
            recomputes = Some(v.trim().parse::<u64>().expect("u64 counter"));
        } else if let Some(v) = line.strip_prefix("Model status:") {
            optimal = v.trim() == "Optimal";
        }
    }
    Stats {
        recomputes: recomputes.unwrap_or_else(|| {
            panic!("{fixture}: stats.dse_recomputes absent from --stats stdout:\n{stdout}")
        }),
        // A missing counter here is the failure mode this whole canary exists to catch: the
        // firing discriminator must be UNGATED so it prints on the default binary the ABBA times.
        batched_recomputes: batched_recomputes.unwrap_or_else(|| {
            panic!(
                "{fixture}: stats.dse_batched_recomputes absent from the default build's --stats \
                 output — the firing counter must be ungated (not behind #[cfg(feature=\
                 \"stats\")]):\n{stdout}"
            )
        }),
        optimal,
    }
}

/// Assert the guard-only firing contract on one fixture: the batched kernel fires under the shipped
/// default AND the explicit ON, never under the explicit OFF, with the recompute proven non-vacuous.
///
/// `min_recomputes` is a **margin floor**, not a count. The distinction matters: this file refuses
/// to assert an exact count because `dse_recomputes` legitimately drifts by a ulp-path pivot or two
/// between arms, and pinning equality would bake in the nondeterminism REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) rejects. But
/// `> 0` proved to be no guard at all — it stayed satisfied while ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) walked 25fv47 from 30-32
/// recomputes to exactly 1, one pivot from vacuity, and nothing said a word. A floor set well below
/// the measured value catches the erosion while there is still room to react.
///
/// `pins` fixes the composition every arm runs under (empty = the shipped defaults); see the heavy
/// tier for why it needs one.
#[track_caller]
fn assert_firing_contract(fixture: &str, min_recomputes: u64, pins: &[&str]) {
    let off = run_stats(fixture, Arm::Off, pins);
    let on = run_stats(fixture, Arm::On, pins);
    let dflt = run_stats(fixture, Arm::Default, pins);

    assert!(
        off.optimal,
        "{fixture}: OFF (carry) arm must solve to Optimal"
    );
    assert!(
        on.optimal,
        "{fixture}: ON (batched) arm must solve to Optimal"
    );
    assert!(
        dflt.optimal,
        "{fixture}: DEFAULT (no-flag) arm must solve to Optimal"
    );

    // Non-vacuity: the weight-rot recompute genuinely fires in every arm, so OFF `batched == 0` means
    // "the carry serviced it", not "the recompute never ran".
    assert!(
        off.recomputes >= min_recomputes,
        "{fixture}: OFF dse_recomputes must be >= {min_recomputes} (the non-vacuity MARGIN, not \
         just > 0), else the batched==0 canary is VACUOUS or about to be — the recompute is the \
         thing the batched kernel services, so a fixture that has stopped storming it certifies \
         nothing. got {}. See 2026-08-20-does-the-batched-kernel-still-fire (Does the batched DSE-recompute kernel still fire on the instances it was promoted on?): this \
         assertion was `> 0` and ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) walked 25fv47 from 30-32 recomputes down to 1 without \
         anyone noticing, because 1 still satisfies `> 0`.",
        off.recomputes,
    );
    assert!(
        on.recomputes >= min_recomputes,
        "{fixture}: ON dse_recomputes must be >= {min_recomputes}. got {}",
        on.recomputes,
    );

    // The discriminator. OFF must never touch the batched kernel; ON must fire it — proving the CLI
    // off-switch reaches the timed binary and the batched path runs in a real solve.
    assert_eq!(
        off.batched_recomputes, 0,
        "{fixture}: carry (--set lp.simplex.method.dual.pricing.steepest.recompute_batched=false) must NOT touch the batched kernel; \
         dse_batched_recomputes must be 0, got {}",
        off.batched_recomputes,
    );
    assert!(
        on.batched_recomputes > 0,
        "{fixture}: ON (--set lp.simplex.method.dual.pricing.steepest.recompute_batched=true) must fire the batched kernel; \
         dse_batched_recomputes must be > 0, got {}",
        on.batched_recomputes,
    );

    // The FLIP TOOK: the no-flag shipped default now fires the batched kernel (was the carry
    // pre-flip). A default that quietly reverted to per-row would be a silent un-ship — this catches
    // it (default-flip-drift-trap-16).
    assert!(
        dflt.batched_recomputes > 0,
        "{fixture}: the SHIPPED DEFAULT (no flag) must fire the batched kernel after the flip; \
         dse_batched_recomputes must be > 0, got {} — the default-ON flip did not take",
        dflt.batched_recomputes,
    );
}

/// Fast tier — small deterministic LPs that storm the recompute cheaply (measured 2026-08-20: afiro
/// 4×, adlittle 5×), so a non-vacuity guard runs in normal CI without a slow solve.
///
/// **This tier does NOT cover the shipped regime, and must not be mistaken for coverage that does.**
/// Both fixtures are an order of magnitude below `DSE_SUSTAIN_MIN_ROWS = 600` (28 and 57 rows), where
/// the below-bar layer-3 recompute still runs by design. They prove the CLI plumbing and the kernel
/// branch, not that the lever does anything on the instances it ships for. That is the heavy tier's
/// job — and the heavy tier is the one that was `#[ignore]`d and failing for a month while this one
/// stayed green (2026-08-20-does-the-batched-kernel-still-fire (Does the batched DSE-recompute kernel still fire on the instances it was promoted on?)).
#[test]
fn batched_recompute_fires_by_default_and_never_when_disabled() {
    for f in ["afiro.mps", "adlittle.mps"] {
        assert_firing_contract(f, 2, &[]);
    }
}

/// Heavy tier — proves the batched kernel fires **above** `DSE_SUSTAIN_MIN_ROWS = 600`, the regime
/// its size-gated economics ship for. The only tier that tests the lever where it is meant to work.
///
/// It used to name the three instances the ABBA timed — `25fv47`, `greenbea`, `degen3` — and
/// that is no longer possible. ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence) removed the DSE weight
/// rot at source, and with it the recompute this kernel exists to service. Measured 2026-08-20 over
/// every repo fixture (`dse_recomputes`, default arm):
///
/// | fixture | rows | recomputes |
/// |---|---|---|
/// | `greenbea` | 2393 | **0** |
/// | `degen3` | 1504 | **0** |
/// | `80bau3b` | 2263 | **0** |
/// | `node-lp-root-qap10` | 1821 | **0** |
/// | `node-lp-root-neos-5107597-kakapo` | 6499 | **0** |
/// | `25fv47` | 822 | **1** (was 30-32) |
/// | `node-lp-root-sct2` | 2152 | **144** |
///
/// `greenbea` and `degen3` are **retired** from this tier: they no longer storm the recompute, so a
/// canary pinned on them asserts nothing. `25fv47` is retired for the subtler reason — at exactly 1
/// it still satisfies `> 0`, which is precisely how this tier went vacuous without a word, and a
/// guard one pivot from silence is not a guard.
///
/// `node-lp-root-sct2` replaces all three, and **the tier's claim narrows honestly with it: it now
/// proves the batched kernel fires above the sustain bar, NOT that it fires across the ABBA's
/// cross-section.** That cross-section can no longer support the claim, and keeping the old sentence
/// over a new fixture would be the same vacuity one level up.
///
/// **The shipped defaults no longer recompute above the sustain bar at all, so the tier pins the
/// composition it needs (2026-09-18).** Two default flips took the regime away, one after the other:
///
/// * ADR 0074 (the packed FT-update scheme is the shipped default) — the blocked kernel walks the
///   carry scheme's U frames, which the packed scheme shares only at a fresh factor. A mid-solve
///   recompute therefore takes the per-row path, and above the bar (no refactorize-time recompute)
///   the batched kernel fired only when a divergence reset happened to land on a refactorize pivot.
///   Measured on sct2 with `lp.simplex.method.dual.pricing.steepest.divergence_max = 30`: 63 recomputes, 0 batched, in every arm.
/// * ADR 0083 (the DSE divergence reset is removed: the field's weight schedule) — the divergence reset was the only recompute
///   left above the bar. With the shipped defaults sct2 reads `dse_recomputes = 0`.
///
/// So every arm runs `--set lp.simplex.factorization.update_scheme=carry --set lp.simplex.method.dual.pricing.steepest.divergence_max=30`, both pre-flip carries, both
/// reachable CLI values; measured 2026-09-18 on sct2 under them: 78 recomputes in every arm, 78
/// batched in the default and ON arms, 0 in OFF (either pin alone reads 0 batched). The pins are
/// identical across the three arms, so the discriminator is still the batched flag alone, and the
/// tier still proves what it was written to prove: the flag reaches the binary, and the batched
/// kernel services a mid-solve recompute above the bar. It no longer claims that this happens under
/// the shipped defaults, because it does not. Below the bar the fast tier covers the shipped
/// defaults, where the refactorize-time recompute runs on a fresh factor.
///
/// Behind `#[ignore]` (slow solve); runs in the nightly `--run-ignored all` job.
#[test]
#[ignore = "slow large LP; run with --run-ignored all to prove the batched kernel fires ABOVE the sustain bar"]
fn batched_recompute_fires_above_the_sustain_bar() {
    // Floor 32 against a measured 78 (2026-09-18, under the pins below; 144 on 2026-08-20
    // before either flip): low enough to absorb ulp-path drift, high enough that a slide
    // toward vacuity trips here long before it reaches zero. The predecessor asserted `> 0` and stayed
    // green all the way down to 1.
    assert_firing_contract(
        "node-lp-root-sct2.mps",
        32,
        &[
            "--set",
            "lp.simplex.factorization.update_scheme=carry",
            "--set",
            "lp.simplex.method.dual.pricing.steepest.divergence_max=30",
        ],
    );
}
