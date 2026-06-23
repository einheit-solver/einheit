//! **The #563 refactor behavior-identity gate** — the regression net that PROVES the
//! `simplex.rs` / `sparse_lu.rs` module split changed *no* solver behavior.
//!
//! #563 is a **pure structural refactor**: a behavior-preserving module split of the two
//! oversized solver files, with the strict constraint of **zero algorithm change and
//! bit-identical solver output** (task #3). That constraint is far stronger than the
//! tolerance-equal "same optimum" bar most of the suite uses ([`common::assert_same_optimum`]
//! — for levers that legitimately reorder pivots / reassociate FP): a module *move* sums the
//! exact same terms in the exact same order, so every observable of a solve must be **equal to
//! the bit**, not merely within `OPT_TOL`. This gate asserts that, the way
//! [`reach_dfs_bit_identity`] does for the #482 DFS rewrite.
//!
//! ## What it pins
//!
//! For each instance it solves with the **carry** config ([`Options::default`] — the compiled
//! default the binary runs with no flags, #16: dual + DSE steepest + bound-flip + cheaper-#22)
//! and asserts the **full behavior fingerprint** against a golden value captured on `main`
//! **before** the refactor:
//!
//!   * `status` and the **exact bits** of the objective (`f64::to_bits`),
//!   * `iters`, `refactorizes`, `residual_refactorizes`, `eta_budget_refactorizes`,
//!     `xb_resyncs`, `singular_repairs`,
//!   * `lu_fill_peak`, `lu_fill_sum`,
//!   * `dse_rechooses`, `dse_recomputes`, `positive_edge_overrides`, `dual_cycle_breaks`,
//!     `bound_flips`, `bound_flip_steps`,
//!   * a stable **FNV-1a hash of the final `x` vertex** and of `basic_vars` (their exact bits
//!     / indices — too long to inline, but pinned), plus their lengths.
//!
//! A module split that accidentally changed *anything* the solver does — a reordered sum, a
//! dropped resync, a different pivot, a changed refactorize cadence — moves at least one of
//! these and fails loudly. Wall-timing fields (`wall_secs`, the `#[cfg(feature="stats")]`
//! `*_nanos` counters) are deliberately **not** in the fingerprint: they are the only
//! legitimately non-deterministic part of a run (REQ-CORRECT-05), so the gate asserts on
//! *behavior*, never on timing.
//!
//! ## Tiers (instance availability)
//!
//!   * **CI tier** — `afiro`, `adlittle`: committed in-crate fixtures, fast, run in PR CI.
//!   * **Hard tier** — `25fv47`, `80bau3b`, `degen3`, `greenbea`: committed fixtures, the
//!     behavior-richest (worst-conditioned + most degenerate) broad-9 instances; `#[ignore]`'d
//!     (slow), run per refactor chunk and by the nightly `--run-ignored all` job.
//!   * **Extended broad-9 tier** — `scfxm2`, `sctap2`, `ganges`, `czprob`, `ship08l`: the rest
//!     of the broad-9 MEDIUM tier, present only in the gitignored benchmark cache (not vendored
//!     as fixtures). `#[ignore]`'d and **skips gracefully** when the cache is absent, so the
//!     gate never flakes in a clean checkout but covers the full broad-9 where the cache exists.
//!
//! ## Updating the golden table
//!
//! These goldens are the **pre-refactor** baseline. The refactor MUST NOT touch them — a chunk
//! that needs them changed is, by definition, not behavior-preserving and must be rejected.
//! They are only ever re-captured after a *deliberate, measured* algorithm change lands on
//! `main` (a lever promotion), never as part of #563. Re-capture with the sibling
//! `_capture_fingerprint` harness on the new `main` and replace the whole table in one commit
//! with a message citing the algorithm change that justified it.

mod common;

use std::path::{Path, PathBuf};

use common::OPT_TOL;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, solve};
use einheit_lp::solution::{Solution, Status};

/// FNV-1a offset basis / prime — a tiny, dependency-free stable hash so the gate can pin the
/// exact `x` vertex and `basic_vars` without inlining thousand-element vectors. Collisions are
/// astronomically unlikely for the structured floating-point / index data here, and the length
/// fields cross-check the structural shape independently.
const FNV_OFFSET: u64 = 1469598103934665603;
const FNV_PRIME: u64 = 1099511628211;

/// One instance's full pre-refactor behavior fingerprint, captured on `main` HEAD. Field order
/// mirrors the `_capture_fingerprint` harness's `GOLDEN|…` line so the table is paste-checkable.
struct Golden {
    name: &'static str,
    status: Status,
    obj_bits: u64,
    iters: u64,
    refactorizes: u64,
    residual_refactorizes: u64,
    eta_budget_refactorizes: u64,
    xb_resyncs: u64,
    singular_repairs: u64,
    lu_fill_peak: u64,
    lu_fill_sum: u64,
    dse_rechooses: u64,
    dse_recomputes: u64,
    positive_edge_overrides: u64,
    dual_cycle_breaks: u64,
    bound_flips: u64,
    bound_flip_steps: u64,
    x_hash: u64,
    bv_hash: u64,
    x_len: usize,
    bv_len: usize,
}

/// The golden table — pre-refactor fingerprints, carry config, captured on `main` (7dea764)
/// by `_capture_fingerprint::capture_fingerprints`. **Do not edit as part of #563.**
const GOLDENS: &[Golden] = &[
    Golden {
        name: "afiro.mps",
        status: Status::Optimal,
        obj_bits: 13870255676800256592,
        iters: 20,
        refactorizes: 2,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 0,
        xb_resyncs: 0,
        singular_repairs: 0,
        lu_fill_peak: 26,
        lu_fill_sum: 26,
        dse_rechooses: 0,
        dse_recomputes: 2,
        positive_edge_overrides: 1,
        dual_cycle_breaks: 0,
        bound_flips: 1,
        bound_flip_steps: 1,
        x_hash: 13176530986989138356,
        bv_hash: 5865419329682298179,
        x_len: 32,
        bv_len: 27,
    },
    Golden {
        name: "adlittle.mps",
        status: Status::Optimal,
        obj_bits: 4686987960775506521,
        iters: 118,
        refactorizes: 3,
        residual_refactorizes: 1,
        eta_budget_refactorizes: 0,
        xb_resyncs: 0,
        singular_repairs: 0,
        lu_fill_peak: 167,
        lu_fill_sum: 311,
        dse_rechooses: 4,
        dse_recomputes: 4,
        positive_edge_overrides: 14,
        dual_cycle_breaks: 0,
        bound_flips: 39,
        bound_flip_steps: 12,
        x_hash: 15323161859797856158,
        bv_hash: 538457161290829473,
        x_len: 97,
        bv_len: 56,
    },
    Golden {
        name: "scfxm2.mps",
        status: Status::Optimal,
        obj_bits: 4675271361566707573,
        iters: 1110,
        refactorizes: 7,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 5,
        xb_resyncs: 250,
        singular_repairs: 0,
        lu_fill_peak: 2230,
        lu_fill_sum: 10375,
        dse_rechooses: 7,
        dse_recomputes: 8,
        positive_edge_overrides: 319,
        dual_cycle_breaks: 0,
        bound_flips: 208,
        bound_flip_steps: 69,
        x_hash: 1319735055952631571,
        bv_hash: 5105134090182035154,
        x_len: 914,
        bv_len: 660,
    },
    Golden {
        name: "sctap2.mps",
        status: Status::Optimal,
        obj_bits: 4655300597483321988,
        iters: 778,
        refactorizes: 5,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 3,
        xb_resyncs: 179,
        singular_repairs: 0,
        lu_fill_peak: 592,
        lu_fill_sum: 2068,
        dse_rechooses: 0,
        dse_recomputes: 5,
        positive_edge_overrides: 58,
        dual_cycle_breaks: 0,
        bound_flips: 0,
        bound_flip_steps: 0,
        x_hash: 15161666816002357379,
        bv_hash: 7187191172772066434,
        x_len: 1880,
        bv_len: 1090,
    },
    Golden {
        name: "ganges.mps",
        status: Status::Optimal,
        obj_bits: 13905639124509884010,
        iters: 1426,
        refactorizes: 9,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 7,
        xb_resyncs: 350,
        singular_repairs: 0,
        lu_fill_peak: 4244,
        lu_fill_sum: 20688,
        dse_rechooses: 0,
        dse_recomputes: 9,
        positive_edge_overrides: 67,
        dual_cycle_breaks: 0,
        bound_flips: 98,
        bound_flip_steps: 94,
        x_hash: 16011961261467680988,
        bv_hash: 3182948437597357340,
        x_len: 1681,
        bv_len: 1309,
    },
    Golden {
        name: "czprob.mps",
        status: Status::Optimal,
        obj_bits: 4701947085525885410,
        iters: 2601,
        refactorizes: 15,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 13,
        xb_resyncs: 650,
        singular_repairs: 0,
        lu_fill_peak: 1757,
        lu_fill_sum: 17028,
        dse_rechooses: 2,
        dse_recomputes: 17,
        positive_edge_overrides: 1294,
        dual_cycle_breaks: 0,
        bound_flips: 1842,
        bound_flip_steps: 148,
        x_hash: 3793983710896386940,
        bv_hash: 13981008566829847439,
        x_len: 3523,
        bv_len: 929,
    },
    Golden {
        name: "ship08l.mps",
        status: Status::Optimal,
        obj_bits: 4700950141419231517,
        iters: 726,
        refactorizes: 5,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 3,
        xb_resyncs: 150,
        singular_repairs: 0,
        lu_fill_peak: 932,
        lu_fill_sum: 2514,
        dse_rechooses: 0,
        dse_recomputes: 5,
        positive_edge_overrides: 0,
        dual_cycle_breaks: 0,
        bound_flips: 0,
        bound_flip_steps: 0,
        x_hash: 12778061802227518560,
        bv_hash: 13982630961970552042,
        x_len: 4283,
        bv_len: 778,
    },
    Golden {
        name: "degen3.mps",
        status: Status::Optimal,
        obj_bits: 13875267582538025013,
        iters: 2953,
        refactorizes: 16,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 14,
        xb_resyncs: 704,
        singular_repairs: 0,
        lu_fill_peak: 16460,
        lu_fill_sum: 167266,
        dse_rechooses: 39,
        dse_recomputes: 23,
        positive_edge_overrides: 1305,
        dual_cycle_breaks: 0,
        bound_flips: 1374,
        bound_flip_steps: 382,
        x_hash: 13208554476758560952,
        bv_hash: 12757784106276082205,
        x_len: 1818,
        bv_len: 1503,
    },
    Golden {
        name: "25fv47.mps",
        status: Status::Optimal,
        obj_bits: 4662771358229495727,
        iters: 2945,
        refactorizes: 17,
        residual_refactorizes: 2,
        eta_budget_refactorizes: 13,
        xb_resyncs: 650,
        singular_repairs: 0,
        lu_fill_peak: 5150,
        lu_fill_sum: 63320,
        dse_rechooses: 48,
        dse_recomputes: 42,
        positive_edge_overrides: 1091,
        dual_cycle_breaks: 0,
        bound_flips: 119,
        bound_flip_steps: 45,
        x_hash: 3682603520889684453,
        bv_hash: 14092249534726135391,
        x_len: 1571,
        bv_len: 821,
    },
    Golden {
        name: "80bau3b.mps",
        status: Status::Optimal,
        obj_bits: 4696727403333120446,
        iters: 3881,
        refactorizes: 21,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 19,
        xb_resyncs: 950,
        singular_repairs: 0,
        lu_fill_peak: 3553,
        lu_fill_sum: 38485,
        dse_rechooses: 0,
        dse_recomputes: 21,
        positive_edge_overrides: 1940,
        dual_cycle_breaks: 0,
        bound_flips: 5181,
        bound_flip_steps: 1359,
        x_hash: 5711265407097660980,
        bv_hash: 12999758543778691448,
        x_len: 9799,
        bv_len: 2021,
    },
    Golden {
        name: "greenbea.mps",
        status: Status::Optimal,
        obj_bits: 13948013546618287705,
        iters: 4333,
        refactorizes: 23,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 21,
        xb_resyncs: 1050,
        singular_repairs: 0,
        lu_fill_peak: 8411,
        lu_fill_sum: 104460,
        dse_rechooses: 9,
        dse_recomputes: 26,
        positive_edge_overrides: 1583,
        dual_cycle_breaks: 0,
        bound_flips: 3684,
        bound_flip_steps: 1173,
        x_hash: 10452488107397320249,
        bv_hash: 17587666792301637719,
        x_len: 5405,
        bv_len: 1851,
    },
];

/// FNV-1a over the exact bits of every `x` component — the final vertex, pinned to the bit.
fn x_hash(x: &[f64]) -> u64 {
    x.iter().fold(FNV_OFFSET, |h, &v| {
        (h ^ v.to_bits()).wrapping_mul(FNV_PRIME)
    })
}

/// FNV-1a over the `basic_vars` index list — the final basis, pinned exactly.
fn bv_hash(bv: &[usize]) -> u64 {
    bv.iter()
        .fold(FNV_OFFSET, |h, &v| (h ^ v as u64).wrapping_mul(FNV_PRIME))
}

/// Where a broad-9 instance lives: vendored fixture (CI-safe) or benchmark cache (local only).
enum Source {
    /// Committed under `tests/fixtures/` — always present.
    Fixture(PathBuf),
    /// Only in the gitignored `benchmarks/cache/instances/` — may be absent in a clean checkout.
    Cache(PathBuf),
    /// Neither path exists (a cache-only instance in a checkout without the cache).
    Missing,
}

fn locate(name: &str) -> Source {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture = manifest.join("tests/fixtures").join(name);
    if fixture.exists() {
        return Source::Fixture(fixture);
    }
    // The cache sits at <repo>/benchmarks/cache/instances. `CARGO_MANIFEST_DIR` is
    // <repo>/crates/einheit-lp, so climb two levels. In a worktree this resolves inside the
    // worktree (where the gitignored cache is absent) — that is the Missing case we skip.
    let cache = manifest.join("../../benchmarks/cache/instances").join(name);
    if cache.exists() {
        return Source::Cache(cache);
    }
    Source::Missing
}

fn load(path: &Path) -> einheit_lp::model::Lp {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    parse_mps(&text).unwrap_or_else(|e| panic!("parse {}: {e:?}", path.display()))
}

fn golden(name: &str) -> &'static Golden {
    GOLDENS
        .iter()
        .find(|g| g.name == name)
        .unwrap_or_else(|| panic!("no golden fingerprint for {name}"))
}

/// **The fingerprint assertion.** Solve `name` with the carry config and assert every behavior
/// field is **bit-equal** to its golden value. Each mismatch reports the field, the golden, and
/// the observed value, so a refactor regression names exactly what it broke.
#[track_caller]
fn assert_behavior_identical(name: &str, sol: &Solution) {
    let g = golden(name);
    // A macro so each field's failure message is specific (which counter drifted) and the
    // assertion site is the field, not a giant struct compare that only says "not equal".
    macro_rules! eq {
        ($field:ident, $got:expr) => {
            assert_eq!(
                $got,
                g.$field,
                "{name}: refactor changed `{}` (golden {}, got {}) — the module split is NOT \
                 behavior-preserving",
                stringify!($field),
                g.$field,
                $got,
            );
        };
    }
    assert_eq!(
        sol.status, g.status,
        "{name}: refactor changed solve status (golden {:?}, got {:?})",
        g.status, sol.status,
    );
    // Objective pinned to the BIT (to_bits), not OPT_TOL — a pure move must not perturb the
    // last ulp. (OPT_TOL is imported only for the known-optimum anchor below.)
    eq!(obj_bits, sol.objective.to_bits());
    eq!(iters, sol.iters);
    eq!(refactorizes, sol.refactorizes);
    eq!(residual_refactorizes, sol.residual_refactorizes);
    eq!(eta_budget_refactorizes, sol.eta_budget_refactorizes);
    eq!(xb_resyncs, sol.xb_resyncs);
    eq!(singular_repairs, sol.singular_repairs);
    eq!(lu_fill_peak, sol.lu_fill_peak);
    eq!(lu_fill_sum, sol.lu_fill_sum);
    eq!(dse_rechooses, sol.dse_rechooses);
    eq!(dse_recomputes, sol.dse_recomputes);
    eq!(positive_edge_overrides, sol.positive_edge_overrides);
    eq!(dual_cycle_breaks, sol.dual_cycle_breaks);
    eq!(bound_flips, sol.bound_flips);
    eq!(bound_flip_steps, sol.bound_flip_steps);
    eq!(x_len, sol.x.len());
    eq!(bv_len, sol.basic_vars.len());
    eq!(x_hash, x_hash(&sol.x));
    eq!(bv_hash, bv_hash(&sol.basic_vars));
}

/// Solve `name` with the carry config and run the full fingerprint gate. Cache-only instances
/// that are absent (clean checkout) skip with a printed note rather than failing — the gate
/// must never flake on the absence of gitignored data.
fn check(name: &str) {
    let lp = match locate(name) {
        Source::Fixture(p) | Source::Cache(p) => load(&p),
        Source::Missing => {
            // The known fingerprint still exists; we just can't reproduce it without the cache.
            eprintln!(
                "refactor_behavior_identity: SKIP {name} — not a fixture and benchmark cache absent \
                 (run from the main checkout, or vendor it as a fixture, to cover this instance)"
            );
            return;
        }
    };
    let sol = solve(&lp, &Options::default());
    assert_behavior_identical(name, &sol);
}

// ============================================================================================
// CI tier — committed fixtures, fast, run in every PR.
// ============================================================================================

#[test]
fn afiro_behavior_identical() {
    check("afiro.mps");
}

#[test]
fn adlittle_behavior_identical() {
    check("adlittle.mps");
}

// ============================================================================================
// Hard tier — committed fixtures, the behavior-richest broad-9 instances (worst-conditioned +
// most degenerate). `#[ignore]`'d (slow); run per refactor chunk and by the nightly job.
// ============================================================================================

#[test]
#[ignore = "slow large Netlib LP; run per refactor chunk / nightly with --run-ignored all"]
fn degen3_behavior_identical() {
    check("degen3.mps");
}

#[test]
#[ignore = "slow large Netlib LP; run per refactor chunk / nightly with --run-ignored all"]
fn fv47_behavior_identical() {
    check("25fv47.mps");
}

#[test]
#[ignore = "slow large Netlib LP; run per refactor chunk / nightly with --run-ignored all"]
fn bau3b_behavior_identical() {
    check("80bau3b.mps");
}

#[test]
#[ignore = "slow large Netlib LP; run per refactor chunk / nightly with --run-ignored all"]
fn greenbea_behavior_identical() {
    check("greenbea.mps");
}

// ============================================================================================
// Extended broad-9 tier — the rest of the MEDIUM tier, cache-only (not vendored). `#[ignore]`'d
// and skips gracefully when the cache is absent. Together with the hard tier this covers the
// full broad-9 wherever the benchmark cache exists.
// ============================================================================================

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); skips if cache absent"]
fn scfxm2_behavior_identical() {
    check("scfxm2.mps");
}

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); skips if cache absent"]
fn sctap2_behavior_identical() {
    check("sctap2.mps");
}

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); skips if cache absent"]
fn ganges_behavior_identical() {
    check("ganges.mps");
}

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); skips if cache absent"]
fn czprob_behavior_identical() {
    check("czprob.mps");
}

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); skips if cache absent"]
fn ship08l_behavior_identical() {
    check("ship08l.mps");
}

// ============================================================================================
// Known-optimum anchor — the golden objective is pinned to the BIT above, but the golden itself
// must agree with the instance's *published* optimum, else the gate would happily freeze a wrong
// answer. This ties the small-fixture goldens to Hager's high-precision reference so a future
// re-capture can't silently bless a drifted optimum. (REQ-CORRECT-01.)
// ============================================================================================

#[test]
fn goldens_match_published_optima() {
    // afiro −464.7531428571, adlittle 225494.96316238036 — published Netlib optima. The golden
    // obj_bits must round-trip to within OPT_TOL of these (they are the same solve, so equality
    // is to the bit, but we assert through the published value to anchor the *meaning*).
    for (name, published) in [
        ("afiro.mps", -464.7531428571),
        ("adlittle.mps", 225_494.963_162_380_36),
    ] {
        let obj = f64::from_bits(golden(name).obj_bits);
        let diff = (obj - published).abs();
        assert!(
            diff <= OPT_TOL,
            "{name}: golden objective {obj} disagrees with the published optimum {published} \
             (|Δ| = {diff:e} > {OPT_TOL:e}) — the frozen fingerprint encodes a WRONG answer",
        );
    }
}
