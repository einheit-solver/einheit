//! **default-flip CLI-delivery canary (lesson).** ADR 0021 (the aggregator gate's revert arm drains multi-substitution (the fixpoint-drip fix)) promotes the paired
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
    run_stats_counter(fixture, extra, "stats.adj_guard_relaxed_patches=")
}

/// The same probe, parameterised by which `--stats` counter to read — one binary invocation serves
/// both ADRs' delivery canaries.
fn run_stats_counter(fixture: &str, extra: &[&str], counter: &str) -> (bool, u64) {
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
        .find_map(|l| l.strip_prefix(counter))
        .unwrap_or_else(|| panic!("{fixture}: {counter} absent from --stats stdout:\n{stdout}"))
        .trim()
        .parse::<u64>()
        .expect("counter parses as u64");
    (optimal, patches)
}

/// **ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default)'s guard is delivered where it still exists — under `--no-u-anchor`.**
///
/// **This assertion was re-scoped at the ADR 0036 (the maintained column store is labelled by anchor, not by U-position) flip, and that is an expectation change, not a
/// pin — read it before trusting it.** The test used to assert that the *no-flag default* fires the
/// consumption-aware guard. It no longer can, and the reason is structural rather than a
/// regression: the anchored column store is the default since ADR 0036 (the maintained column store is labelled by anchor, not by U-position), and its `patch_adj` has **no
/// width term to trade**, so it never evaluates the guard at all. `adj_guard_relaxed_patches` is
/// therefore `0` on the default path *by construction* — ADR 0036 **supersedes** ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default)'s guard
/// wherever the anchored store is on, and leaves it live only under `--no-u-anchor`.
///
/// So this canary now pins ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default)'s claim in ADR 0023's surviving configuration: with
/// `--no-u-anchor` the guard fires (`> 0`), and with the full old carry it does not (`== 0`,
/// non-vacuous). ADR 0036 (the maintained column store is labelled by anchor, not by U-position)'s own delivery is pinned by
/// [`anchored_store_no_flag_delivery`] below, so no coverage is lost — the two ADRs now have one
/// canary each.
#[test]
#[ignore = "slow LP solves; run with --run-ignored all to tie the flip canary to the ship-gate cells"]
fn no_flag_default_delivers_the_guard() {
    for f in ["ran14x18-disj-8.mps", "degen3.mps", "greenbea.mps"] {
        let (opt_default, fired) = run_stats(f, &["--no-u-anchor"]);
        assert!(opt_default, "{f}: --no-u-anchor must reach Optimal");
        assert!(
            fired > 0,
            "{f}: with the anchored store off, the flipped guard default must fire \
             (adj_guard_relaxed_patches > 0) — proof ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default) still reaches the binary; got 0"
        );

        let (opt_carry, carry) = run_stats(
            f,
            &[
                "--no-ft-update-column-u",
                "--no-adj-guard-consumption",
                "--no-u-anchor",
            ],
        );
        assert!(
            opt_carry,
            "{f}: the old carry off-switch must reach Optimal"
        );
        assert_eq!(
            carry, 0,
            "{f}: the full old carry must NOT fire the guard \
             (adj_guard_relaxed_patches == 0) — the off-switch must reach the binary"
        );
    }
}

/// **ADR 0036 (the maintained column store is labelled by anchor, not by U-position)'s delivery canary — the surface-1 check, as a test rather than only a cert step.**
/// `main.rs` can hard-code its own arg defaults independently of `Options::default()`, so a library
/// flip need not reach the binary; and nothing else in the suite can see that, because every other
/// test constructs `Options` directly. The no-flag binary must commit under the anchored store, and
/// `--no-u-anchor` must record zero — which also proves a post-flip carry arm is still constructible
/// for any future ABBA.
#[test]
#[ignore = "slow LP solves; run with --run-ignored all to tie the flip canary to the ship-gate cells"]
fn anchored_store_no_flag_delivery() {
    for f in ["ran14x18-disj-8.mps", "degen3.mps", "greenbea.mps"] {
        let (opt_default, anchored) = run_stats_counter(f, &[], "stats.anchor_updates=");
        assert!(opt_default, "{f}: no-flag default must reach Optimal");
        assert!(
            anchored > 0,
            "{f}: the flipped default must COMMIT under the anchored store with NO flags \
             (anchor_updates > 0) — proof the ADR 0036 (the maintained column store is labelled by anchor, not by U-position) flip reached the binary; got 0"
        );

        let (opt_off, off) = run_stats_counter(f, &["--no-u-anchor"], "stats.anchor_updates=");
        assert!(opt_off, "{f}: --no-u-anchor must reach Optimal");
        assert_eq!(
            off, 0,
            "{f}: --no-u-anchor must record zero anchored commits — without a working off-switch \
             no post-flip ABBA can construct an A arm"
        );
    }
}
