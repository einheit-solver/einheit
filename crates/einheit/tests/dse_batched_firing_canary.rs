//! **The #12 batched DSE-recompute FIRING CANARY — binary-level non-vacuity for the #922 flip.**
//!
//! The unit-level correctness gate ([`dse_recompute_batched_gate`](../dse_recompute_batched_gate.rs))
//! proves the #922 blocked B⁻ᵀ kernel *computes the right norms* and *fires at the unit level*
//! (`btran_row_norms` returns `true` when armed). But it arms the lever by toggling the
//! [`SparseLu`](einheit_lp::basis::SparseLu) cell directly in-process — so it **cannot** prove the
//! three things the #922 flip actually depends on:
//!
//!   1. that the CLI flags (`--dse-recompute-batched` / `--no-dse-recompute-batched`) are **plumbed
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
//!   * **default** (no flag) and **ON** (`--dse-recompute-batched`): `dse_batched_recomputes > 0` —
//!     the batched kernel serviced ≥1 weight-rot recompute in the real solve.
//!   * **OFF** (`--no-dse-recompute-batched`): `dse_batched_recomputes == 0` — the per-row carry
//!     serviced every recompute — **and** `dse_recomputes > 0`, so the zero is **non-vacuous** (the
//!     recompute genuinely fired; the batched kernel simply did not service it).
//!
//! We assert only `> 0` / `== 0`, **never a specific count**: `dse_recomputes` legitimately differs
//! across arms (25fv47: 30 OFF vs 32 ON) under the ≤1-ulp path drift the batched kernel introduces —
//! asserting equality would bake in the run-to-run nondeterminism REQ-CORRECT-05 explicitly rejects.
//! This is the "non-vacuity on the timed binary" complement to the unit gate; the same-optimum
//! guarantee is the sibling gate's job ([`dse_recompute_batched_gate::same_optimum_fast_netlib`]).

use std::path::PathBuf;
use std::process::Command;

/// Filesystem path to a fixture under `einheit-lp/tests/fixtures/` — the subprocess needs the path,
/// whereas the shared `common::fixture` helper returns the file *contents*. The canary lives beside
/// the `einheit` binary (#1083 — the CLI moved here when the two binaries were unified) while the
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
    /// No flag — exercise the **shipped default** (batched-ON since the #922 flip).
    Default,
    /// Explicit `--dse-recompute-batched` (re-affirms the default; keeps ABBA arms symmetric).
    On,
    /// Explicit `--no-dse-recompute-batched` — the per-row carry off-switch.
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
/// toggle.
fn run_stats(fixture: &str, arm: Arm) -> Stats {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp").arg(fixture_path(fixture)).arg("--stats");
    match arm {
        Arm::Default => {}
        Arm::On => {
            cmd.arg("--dse-recompute-batched");
        }
        Arm::Off => {
            cmd.arg("--no-dse-recompute-batched");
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
        // A missing counter here is the failure mode this whole canary exists to catch: the #922
        // firing discriminator must be UNGATED so it prints on the default binary the ABBA times.
        batched_recomputes: batched_recomputes.unwrap_or_else(|| {
            panic!(
                "{fixture}: stats.dse_batched_recomputes absent from the default build's --stats \
                 output — the #922 firing counter must be ungated (not behind #[cfg(feature=\
                 \"stats\")]):\n{stdout}"
            )
        }),
        optimal,
    }
}

/// Assert the guard-only firing contract on one fixture: the batched kernel fires under the shipped
/// default AND the explicit ON, never under the explicit OFF, with the recompute proven non-vacuous.
#[track_caller]
fn assert_firing_contract(fixture: &str) {
    let off = run_stats(fixture, Arm::Off);
    let on = run_stats(fixture, Arm::On);
    let dflt = run_stats(fixture, Arm::Default);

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
        off.recomputes > 0,
        "{fixture}: OFF dse_recomputes must be > 0, else the batched==0 canary is VACUOUS (the \
         recompute never fired — refresh the fixture to one that storms the DSE recompute). got {}",
        off.recomputes,
    );
    assert!(
        on.recomputes > 0,
        "{fixture}: ON dse_recomputes must be > 0. got {}",
        on.recomputes,
    );

    // The discriminator. OFF must never touch the batched kernel; ON must fire it — proving the CLI
    // off-switch reaches the timed binary and the batched path runs in a real solve.
    assert_eq!(
        off.batched_recomputes, 0,
        "{fixture}: carry (--no-dse-recompute-batched) must NOT touch the batched kernel; \
         dse_batched_recomputes must be 0, got {}",
        off.batched_recomputes,
    );
    assert!(
        on.batched_recomputes > 0,
        "{fixture}: ON (--dse-recompute-batched) must fire the batched kernel; \
         dse_batched_recomputes must be > 0, got {}",
        on.batched_recomputes,
    );

    // The #922 FLIP TOOK: the no-flag shipped default now fires the batched kernel (was the carry
    // pre-flip). A default that quietly reverted to per-row would be a silent un-ship — this catches
    // it (default-flip-drift-trap-16).
    assert!(
        dflt.batched_recomputes > 0,
        "{fixture}: the SHIPPED DEFAULT (no flag) must fire the batched kernel after the #922 flip; \
         dse_batched_recomputes must be > 0, got {} — the default-ON flip did not take",
        dflt.batched_recomputes,
    );
}

/// Fast tier — deterministic small Netlib LPs that reliably storm the DSE weight-rot recompute (afiro
/// fires it 2×, adlittle 4×), so the non-vacuity guard has margin without a slow solve. Two fixtures
/// so the whole test cannot go vacuous unless BOTH stop storming.
#[test]
fn batched_recompute_fires_by_default_and_never_when_disabled() {
    for f in ["afiro.mps", "adlittle.mps"] {
        assert_firing_contract(f);
    }
}

/// Hard tier — the instances the #922 ABBA actually times (25fv47 storms the recompute 30–32×,
/// greenbea/degen3 heavily). Ties the firing canary to the ABBA's own cross-section. Behind
/// `#[ignore]` (slow large Netlib solves); runs in the nightly `--run-ignored all` job.
#[test]
#[ignore = "slow large Netlib LPs; run with --run-ignored all to tie the firing canary to the #922 ABBA instances"]
fn batched_recompute_fires_on_abba_heavies() {
    for f in ["25fv47.mps", "greenbea.mps", "degen3.mps"] {
        assert_firing_contract(f);
    }
}
