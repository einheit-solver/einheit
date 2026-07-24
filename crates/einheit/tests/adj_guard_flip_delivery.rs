//! **#1215 default-flip CLI-delivery canary (#1196 lesson).** ADR 0021 promotes the paired
//! configuration (`ft_update_column_u` + `adj_guard_consumption`) to the compiled default. A default
//! flip only matters if the **no-flag** path — the binary the ABBA and every user actually run —
//! delivers it. Unit/gate tests that arm the config with explicit flags cannot prove that: they would
//! pass even if the `Options` default never moved. This canary runs the real `einheit lp` binary and
//! reads the **ungated public** `stats.adj_guard_relaxed_patches` counter (a guard-only discriminator:
//! incremented only when the relaxed guard patches a bump the shipped ×3 guard would have declined):
//!
//!   * **no flag** (the flipped default): `adj_guard_relaxed_patches > 0` — the guard reached the timed
//!     binary and rescued wide bumps on the very dense cell it was built to fix (ran14x18-disj-8).
//!   * **old carry** (`--no-ft-update-column-u --no-adj-guard-consumption`): `== 0` — the off-switch
//!     reaches the binary, so the old A-arm stays reachable (default-flip-drift-trap-16), and the zero
//!     is **non-vacuous** (the same solve otherwise fires the guard).
//!
//! Asserts only `> 0` / `== 0`, never a specific count. `#[ignore]` (slow solves) — runs in the
//! nightly `--run-ignored all` job.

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

/// Run `einheit lp <fixture> --stats <extra…>` and return `(status_optimal, adj_guard_relaxed_patches)`.
fn run_stats(fixture: &str, extra: &[&str]) -> (bool, u64) {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp").arg(fixture_path(fixture)).arg("--stats");
    for a in extra {
        cmd.arg(a);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin} on {fixture}: {e}"));
    assert!(
        out.status.success(),
        "{fixture} {extra:?}: binary exited non-zero\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let optimal = stdout.contains("Model status: Optimal");
    let patches = stdout
        .lines()
        .find_map(|l| l.strip_prefix("stats.adj_guard_relaxed_patches="))
        .unwrap_or_else(|| {
            panic!(
                "{fixture}: stats.adj_guard_relaxed_patches absent from --stats stdout:\n{stdout}"
            )
        })
        .trim()
        .parse::<u64>()
        .expect("counter parses as u64");
    (optimal, patches)
}

/// **The flipped default delivers the guard; the off-switch reaches the binary.** On the dense cell the
/// guard was built to fix, the no-flag default fires it (`> 0`) and the explicit old-carry off-switch
/// does not (`== 0`, non-vacuous) — both Optimal.
#[test]
#[ignore = "slow LP solves; run with --run-ignored all to tie the flip canary to the ship-gate cells"]
fn no_flag_default_delivers_the_guard() {
    for f in ["ran14x18-disj-8.mps", "degen3.mps", "greenbea.mps"] {
        let (opt_default, fired) = run_stats(f, &[]);
        assert!(opt_default, "{f}: no-flag default must reach Optimal");
        assert!(
            fired > 0,
            "{f}: the flipped default must fire the consumption-aware guard with NO flags \
             (adj_guard_relaxed_patches > 0) — proof the flip reached the timed binary; got 0"
        );

        let (opt_carry, carry) = run_stats(
            f,
            &["--no-ft-update-column-u", "--no-adj-guard-consumption"],
        );
        assert!(
            opt_carry,
            "{f}: the old carry off-switch must reach Optimal"
        );
        assert_eq!(
            carry, 0,
            "{f}: the old carry (--no-ft-update-column-u --no-adj-guard-consumption) must NOT fire the \
             guard (adj_guard_relaxed_patches == 0) — the off-switch must reach the binary"
        );
    }
}
