//! **FT-update default-flip CLI-delivery canaries (lesson).** A default flip only matters if the
//! **no-flag** path — the binary the ABBA and every user actually run — delivers it. Unit/gate tests
//! that arm a configuration with explicit `Options` cannot prove that: they would pass even if
//! `main.rs` hard-coded its own arg default and the `Options` default never reached the binary. These
//! canaries run the real `einheit lp` binary and read **ungated public** `--stats` counters, one
//! canary per FT-update default:
//!
//!   * **ADR 0074 (the packed FT-update scheme is the shipped default)** — the no-flag binary runs
//!     the packed scheme (`packed_updates > 0`), and `lp.simplex.factorization.update.scheme = "carry"` reaches the pre-flip carry
//!     (`== 0`).
//!   * **ADR 0036 (the maintained column store is labelled by anchor, not by U-position)** — inside
//!     the carry scheme, the anchored store is the default (`anchor_updates > 0` under
//!     `lp.simplex.factorization.update.scheme = "carry"` alone), and `lp.simplex.factorization.update.column_driven.anchor = false` turns it off (`== 0`).
//!   * **ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default)**
//!     — under `--set lp.simplex.factorization.update.scheme=carry --set lp.simplex.factorization.update.column_driven.anchor=false` the consumption-aware guard fires
//!     (`adj_guard_relaxed_patches > 0`), and the full old carry does not (`== 0`).
//!
//! **Why the last two need `lp.simplex.factorization.update.scheme = "carry"`.** The anchored store and the consumption-aware guard
//! are both mechanisms of the carry scheme's FT update (the bump retriangularization and its
//! maintained column store). The packed scheme is a different update with its own column-wise `U`,
//! and it runs neither, so on a no-flag solve both counters read `0` by construction — not because
//! their defaults failed to arrive. Their defaults (`column_driven_anchor`, `column_driven_update`,
//! `column_driven_consumption_guard`, all on) still reach the binary and still decide how the carry scheme
//! runs, which is what the canaries now pin.
//!
//! Asserts only `> 0` / `== 0`, never a specific count. `#[ignore]` (slow solves) — runs in the
//! nightly `--run-ignored all` job.

use std::path::PathBuf;
use std::process::Command;

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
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
/// every canary in this file.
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

/// **ADR 0074 (the packed FT-update scheme is the shipped default) — the delivery canary.**
/// The no-flag binary must run the packed scheme, and `lp.simplex.factorization.update.scheme = "carry"` must reach the pre-flip
/// carry, which is also the A arm of any re-race and the configuration the two canaries below need.
/// The library-level half of this pin (`Options::default()` is packed) lives in the packed scheme's
/// own gate; only a binary run can see a CLI default that disagrees with it.
#[test]
#[ignore = "slow LP solves; run with --run-ignored all to tie the flip canary to the ship-gate cells"]
fn packed_scheme_no_flag_delivery() {
    for f in ["ran14x18-disj-8.mps", "degen3.mps", "greenbea.mps"] {
        let (opt_default, packed) = run_stats_counter(f, &[], "stats.packed_updates=");
        assert!(opt_default, "{f}: no-flag default must reach Optimal");
        assert!(
            packed > 0,
            "{f}: the no-flag default must run the packed FT-update scheme (packed_updates > 0) — \
             proof the packed-scheme default reached the binary; got 0"
        );

        let (opt_carry, carry) = run_stats_counter(
            f,
            &["--set", "lp.simplex.factorization.update.scheme=carry"],
            "stats.packed_updates=",
        );
        assert!(
            opt_carry,
            "{f}: --set lp.simplex.factorization.update.scheme=carry must reach Optimal"
        );
        assert_eq!(
            carry, 0,
            "{f}: --set lp.simplex.factorization.update.scheme=carry must record zero packed updates — without a working off-switch \
             no re-race can construct the carry arm"
        );
    }
}

/// **ADR 0036 (the maintained column store is labelled by anchor, not by U-position) — the delivery
/// canary, inside the carry scheme.** `main.rs` reads `column_driven_anchor`'s default independently of the FT
/// scheme, so a CLI default that drifted from `Options::default()` would still be invisible to every
/// test that builds `Options` directly.
///
/// Since the packed default, the anchored store is not on the no-flag path at all: it belongs to
/// the carry scheme's update. So this pins the one thing about it a binary can still get wrong:
/// `lp.simplex.factorization.update.scheme = "carry"` alone commits under the anchored store, and `--set lp.simplex.factorization.update.scheme=carry --set lp.simplex.factorization.update.column_driven.anchor=false`
/// records zero, which keeps the pre-anchored carry constructible for any future ABBA.
#[test]
#[ignore = "slow LP solves; run with --run-ignored all to tie the flip canary to the ship-gate cells"]
fn anchored_store_is_the_carry_scheme_default() {
    for f in ["ran14x18-disj-8.mps", "degen3.mps", "greenbea.mps"] {
        let (opt_default, anchored) = run_stats_counter(
            f,
            &["--set", "lp.simplex.factorization.update.scheme=carry"],
            "stats.anchor_updates=",
        );
        assert!(
            opt_default,
            "{f}: --set lp.simplex.factorization.update.scheme=carry must reach Optimal"
        );
        assert!(
            anchored > 0,
            "{f}: under --set lp.simplex.factorization.update.scheme=carry with no other flag the FT update must COMMIT under the \
             anchored store (anchor_updates > 0) — proof the anchored-store default reaches the \
             binary; got 0"
        );

        let (opt_off, off) = run_stats_counter(
            f,
            &[
                "--set",
                "lp.simplex.factorization.update.scheme=carry",
                "--set",
                "lp.simplex.factorization.update.column_driven.anchor=false",
            ],
            "stats.anchor_updates=",
        );
        assert!(
            opt_off,
            "{f}: --set lp.simplex.factorization.update.scheme=carry --set lp.simplex.factorization.update.column_driven.anchor=false must reach Optimal"
        );
        assert_eq!(
            off, 0,
            "{f}: --set lp.simplex.factorization.update.column_driven.anchor=false must record zero anchored commits — without a working off-switch \
             no ABBA can construct the pre-anchored carry arm"
        );
    }
}

/// **ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default)
/// — the guard is delivered where it still exists, under `--set lp.simplex.factorization.update.scheme=carry --set lp.simplex.factorization.update.column_driven.anchor=false`.**
///
/// **This canary has been re-scoped twice, and both times it was an expectation change rather than a
/// weakened pin.** It began as "the no-flag default fires the consumption-aware guard".
///
/// - At the anchored-store flip, ADR 0036 (the maintained column store is labelled by anchor, not by U-position),
///   the anchored store became the default, and its `patch_adj` has **no width term to trade**, so it
///   never evaluates the guard: the guard stayed live only under `lp.simplex.factorization.update.column_driven.anchor = false`.
/// - At the packed-scheme flip, ADR 0074 (the packed FT-update scheme is the shipped default), the
///   whole carry-scheme update left the default path, so the guard is live only under
///   `--set lp.simplex.factorization.update.scheme=carry --set lp.simplex.factorization.update.column_driven.anchor=false`.
///
/// On a no-flag solve `adj_guard_relaxed_patches` is therefore `0` by construction. This canary pins
/// the guard's claim in its surviving configuration: there it fires (`> 0`), and with the full old
/// carry it does not (`== 0`, non-vacuous because the same scheme fires it one flag pair earlier).
/// The anchored store's and the packed scheme's own deliveries are pinned by
/// [`anchored_store_is_the_carry_scheme_default`] and [`packed_scheme_no_flag_delivery`].
#[test]
#[ignore = "slow LP solves; run with --run-ignored all to tie the flip canary to the ship-gate cells"]
fn carry_scheme_delivers_the_guard() {
    for f in ["ran14x18-disj-8.mps", "degen3.mps", "greenbea.mps"] {
        let (opt_default, fired) = run_stats(
            f,
            &[
                "--set",
                "lp.simplex.factorization.update.scheme=carry",
                "--set",
                "lp.simplex.factorization.update.column_driven.anchor=false",
            ],
        );
        assert!(
            opt_default,
            "{f}: --set lp.simplex.factorization.update.scheme=carry --set lp.simplex.factorization.update.column_driven.anchor=false must reach Optimal"
        );
        assert!(
            fired > 0,
            "{f}: in the carry scheme with the anchored store off, the guard default must fire \
             (adj_guard_relaxed_patches > 0) — proof the consumption-aware guard default still \
             reaches the binary; got 0"
        );

        let (opt_carry, carry) = run_stats(
            f,
            &[
                "--set",
                "lp.simplex.factorization.update.scheme=carry",
                "--set",
                "lp.simplex.factorization.update.column_driven.enabled=false",
                "--set",
                "lp.simplex.factorization.update.column_driven.consumption_guard=false",
                "--set",
                "lp.simplex.factorization.update.column_driven.anchor=false",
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
