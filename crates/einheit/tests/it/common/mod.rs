//! Shared helpers for einheit's integration tests.
//!
//! These keep the test bodies about *correctness properties* rather than
//! plumbing: load a fixture, reconstruct a column as a `row -> value` map (so a
//! test asserts the *content* of column `j` of `A` without coupling to a
//! particular CSC ordering or to whether explicit zeros are stored), and check
//! that a returned primal point is feasible and that its objective is
//! self-consistent.
//!
//! Tolerances mirror the solver defaults (`Options::default()`, 1e-7) and the
//! task's stated 1e-6 acceptance band for hand-computed / reference optima.

#![allow(dead_code)]
// not every test binary uses every helper
// Each integration-test binary compiles its own copy of this module, so helpers
// it doesn't call look both dead and unreachably-`pub`. Both are expected for a
// shared test-helper module; silence them here rather than per item.
#![allow(unreachable_pub)]

pub mod decimal;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use einheit::lp::solution::{Solution, Status};
use einheit::model::Model;

/// Absolute tolerance for objective-vs-known-optimum comparisons (task spec).
pub const OPT_TOL: f64 = 1e-6;

/// Absolute tolerance for feasibility / objective-consistency checks. Slightly
/// looser than the solver's internal `feasibility_tol` (1e-7) so a solution
/// sitting exactly on a tolerance boundary does not flake the check.
pub const FEAS_TOL: f64 = 1e-6;

/// Read a fixture under `tests/fixtures/` as a string.
#[must_use]
pub fn fixture(name: &str) -> String {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("tests");
    path.push("fixtures");
    path.push(name);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()))
}

/// Reconstruct column `j` of the CSC matrix `A` as a `row_index -> coefficient`
/// map, summing any duplicate entries. Ordering- and zero-padding-agnostic.
#[must_use]
pub fn column(lp: &Model, j: usize) -> BTreeMap<usize, f64> {
    let mut col = BTreeMap::new();
    for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
        *col.entry(lp.row_idx[k]).or_insert(0.0) += lp.val[k];
    }
    col
}

/// Assert that two floats agree within `tol`, with an informative message.
///
/// Equal infinities of the same sign count as equal (so `±∞` bounds compare
/// cleanly — `(-∞) - (-∞)` is `NaN`, which a naive difference test would reject).
#[track_caller]
pub fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    if actual == expected {
        return; // exact, incl. matching ±∞
    }
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{what}: expected {expected}, got {actual} (|Δ| = {diff:e} > {tol:e})"
    );
}

/// Assert two floats agree to a **relative** tolerance: `|actual − expected| ≤
/// rel_tol · |expected|` (with a tiny absolute floor so values near zero don't
/// divide-by-near-zero). Use this for large-magnitude reference optima where an
/// absolute band is the wrong tool — e.g. greenbea's optimum ≈ −7.26e7 is only
/// published to three decimals, so a 1e-6 *absolute* check would spuriously fail
/// a solve that is correct to ~1e-12 *relative*.
#[track_caller]
pub fn assert_close_rel(actual: f64, expected: f64, rel_tol: f64, what: &str) {
    if actual == expected {
        return; // exact, incl. matching ±∞
    }
    let diff = (actual - expected).abs();
    // Absolute floor: `rel_tol` itself, so the bound never collapses to 0 when
    // `expected == 0`.
    let bound = rel_tol * expected.abs().max(1.0);
    assert!(
        diff <= bound,
        "{what}: expected {expected}, got {actual} \
         (|Δ| = {diff:e} > {rel_tol:e}·max(|expected|,1) = {bound:e})"
    );
}

/// Look up a variable's index by name (parser-order independent assertions).
#[must_use]
pub fn col_index(lp: &Model, name: &str) -> usize {
    lp.col_names
        .iter()
        .position(|c| c == name)
        .unwrap_or_else(|| panic!("no column named {name:?}; have {:?}", lp.col_names))
}

/// Look up a constraint's index by name.
#[must_use]
pub fn row_index(lp: &Model, name: &str) -> usize {
    lp.row_names
        .iter()
        .position(|r| r == name)
        .unwrap_or_else(|| panic!("no row named {name:?}; have {:?}", lp.row_names))
}

/// Recompute `row_activity = A x` for every row, from the CSC columns.
#[must_use]
pub fn row_activities(lp: &Model, x: &[f64]) -> Vec<f64> {
    let mut act = vec![0.0; lp.num_rows()];
    for (j, &xj) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * xj;
        }
    }
    act
}

/// Recompute the objective `cᵀx + c₀` in the model's original sense, directly
/// from the model data — the independent oracle for [`Solution::objective`].
#[must_use]
pub fn objective_of(lp: &Model, x: &[f64]) -> f64 {
    let dot: f64 = lp.obj.iter().zip(x).map(|(c, xi)| c * xi).sum();
    dot + lp.obj_offset
}

/// Assert a returned primal point is genuinely feasible (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.)): it
/// respects every column bound and every row's `[lower, upper]` window, and the
/// reported [`Solution::objective`] matches `cᵀx + c₀` recomputed from the model
/// (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)). Tolerant of `±∞` bounds.
///
/// Uses an **absolute** [`FEAS_TOL`] band on every bound/activity. This is the right
/// oracle for well-scaled LPs (the common case), but it is *too strict* on
/// large-magnitude rows: a row whose activity is `~6700` carries a residual of
/// `~κ·ε·M` through an ill-conditioned basis that can exceed `1e-6` while the point
/// is genuinely feasible (`~1e-9` *relative*). For those, use
/// [`assert_feasible_and_consistent_rel`] — the same check with the solver's own
/// **relative** bar (`feas·(1 + |scale|)`, [`crate`]'s `bound_violation_tol`).
#[track_caller]
pub fn assert_feasible_and_consistent(lp: &Model, sol: &Solution) {
    // Absolute policy: a fixed band regardless of the bound/activity magnitude.
    assert_feasible_and_consistent_with(lp, sol, |_scale| FEAS_TOL);
}

/// Like [`assert_feasible_and_consistent`] but with a **relative** feasibility band,
/// `FEAS_TOL·(1 + |scale|)`, where `scale` is the magnitude of the value and the bound it is
/// compared against — mirroring the solver's own relative certification bar
/// (`Solver::bound_violation_tol`). Use this for **ill-conditioned or large-magnitude** LPs (e.g.
/// the 12×12 Vandermonde fixture, row activities `~6700`), where an absolute `1e-6` band would
/// itself falsely reject a genuinely feasible point — the very pitfall this helper exists for. The
/// objective consistency check stays relative to the objective magnitude for the same reason.
#[track_caller]
pub fn assert_feasible_and_consistent_rel(lp: &Model, sol: &Solution) {
    // Relative policy: the band scales with the magnitude of what is being compared,
    // so a large-magnitude row is judged on its *relative* residual.
    assert_feasible_and_consistent_with(lp, sol, |scale| FEAS_TOL * (1.0 + scale));
}

/// Shared core of the feasibility/consistency oracle, parameterised by a per-element
/// tolerance `band(scale) -> tol` where `scale` is the magnitude of the value and the
/// bound being compared. The absolute and relative public variants differ only in
/// `band`. `±∞` bounds are skipped (never violated, and would make a relative band
/// infinite).
#[track_caller]
fn assert_feasible_and_consistent_with(lp: &Model, sol: &Solution, band: impl Fn(f64) -> f64) {
    assert_eq!(
        sol.x.len(),
        lp.num_cols(),
        "primal vector length must equal the number of variables"
    );

    // Finite magnitude, so an `±∞` bound contributes 0 to the scale instead of `inf`.
    let finite = |x: f64| if x.is_finite() { x.abs() } else { 0.0 };

    for (j, (&xj, (&lo, &hi))) in sol
        .x
        .iter()
        .zip(lp.col_lower.iter().zip(&lp.col_upper))
        .enumerate()
    {
        assert!(xj.is_finite(), "x[{j}] is not finite: {xj}");
        let tol = band(finite(xj).max(finite(lo)).max(finite(hi)));
        assert!(
            xj >= lo - tol,
            "x[{j}] = {xj} below lower bound {lo} (tol {tol:e})"
        );
        assert!(
            xj <= hi + tol,
            "x[{j}] = {xj} above upper bound {hi} (tol {tol:e})"
        );
    }

    let act = row_activities(lp, &sol.x);
    for (i, (&a, (&lo, &hi))) in act
        .iter()
        .zip(lp.row_lower.iter().zip(&lp.row_upper))
        .enumerate()
    {
        let tol = band(finite(a).max(finite(lo)).max(finite(hi)));
        assert!(
            a >= lo - tol,
            "row {i} activity {a} below row_lower {lo} (tol {tol:e})"
        );
        assert!(
            a <= hi + tol,
            "row {i} activity {a} above row_upper {hi} (tol {tol:e})"
        );
    }

    // Objective consistency, relative to the objective magnitude (the same reasoning:
    // a large objective carries a proportionally larger round-off).
    assert_close(
        sol.objective,
        objective_of(lp, &sol.x),
        band(sol.objective.abs()),
        "reported objective vs cᵀx + c₀ recomputed from the model",
    );
}

/// Which feasibility band [`assert_same_optimum`] judges the returned point on: an
/// absolute `FEAS_TOL` for well-scaled instances, or a magnitude-relative band for the
/// large / ill-conditioned ones (a flat `1e-6` would falsely reject a genuinely feasible
/// point whose row activities run to `~1e4`). Selects between
/// [`assert_feasible_and_consistent`] and [`assert_feasible_and_consistent_rel`].
#[derive(Clone, Copy)]
pub enum FeasBand {
    Absolute,
    Relative,
}

/// **The same-optimum correctness oracle** — the shared gate for any lever that may change the
/// *answer path* but must never change the *answer*, i.e. a **non-bit-identical** flip (it reorders
/// pivots / reassociates floating-point, so the exact-`==` reachable-set gate does not apply). The
/// guarantee (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and
/// its objective equals the proven optimum within tolerances.) and
/// REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode —
/// timing, search path, and which optimal solution is returned may vary run to run, but the
/// reported optimal objective value is always the true optimum.)): the reported optimum is a
/// property of the *instance*, not the run — so the lever may change iteration count, search path,
/// even *which* optimal vertex is returned, but `challenger` must reach the **same objective** as
/// the `oracle` (the lever-off carry) within [`OPT_TOL`], and both points must be feasible +
/// objective-consistent in the original variable space.
///
/// Decoupled from *how* each arm is produced: the caller passes the two already-computed
/// [`Solution`]s (the routing-flip consumer toggles a basis flag and runs `solve_with_basis`; the
/// presolve-rule consumer round-trips through `presolve → solve(reduced) → postsolve`), and
/// this asserts only the observable outcome. Never asserts exact `==`, the iteration count,
/// or a specific vertex (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) — the lever legitimately changes all three).
///
/// `oracle` is the lever-OFF carry (the trusted answer); `challenger` is the lever-ON arm.
#[track_caller]
pub fn assert_same_optimum(
    name: &str,
    lp: &Model,
    oracle: &Solution,
    challenger: &Solution,
    band: FeasBand,
) {
    assert_eq!(
        oracle.status,
        Status::Optimal,
        "{name}: oracle (lever OFF, the carry) must solve Optimal — it is the trusted answer",
    );
    assert_eq!(
        challenger.status,
        Status::Optimal,
        "{name}: challenger (lever ON) must also solve Optimal, not {:?}",
        challenger.status,
    );
    // Same optimum — the lever is invisible to the answer (objective is a property of the
    // instance, not the run).
    assert_close(
        challenger.objective,
        oracle.objective,
        OPT_TOL,
        &format!("{name}: challenger (lever ON) objective vs the oracle (lever OFF) optimum"),
    );
    // Both points feasible + objective-consistent in the original space (the challenger may
    // land a different optimal vertex — REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) — but it must be a real one).
    match band {
        FeasBand::Absolute => {
            assert_feasible_and_consistent(lp, oracle);
            assert_feasible_and_consistent(lp, challenger);
        }
        FeasBand::Relative => {
            assert_feasible_and_consistent_rel(lp, oracle);
            assert_feasible_and_consistent_rel(lp, challenger);
        }
    }
}

// =================================================================================================
// Non-vacuity arm — the lever genuinely ENGAGES
// =================================================================================================
//
// [`assert_same_optimum`] only *means* something if the challenger (lever ON) actually did something
// different from the oracle (lever OFF). If the lever never fired on the fixtures — a gate threshold
// it never crossed, a reduction rule that matched nothing, a routing flip that never re-routed — then
// ON ≡ OFF and "same optimum" is trivially, vacuously true: the gate asserts **nothing**. Every
// same-optimum gate therefore needs a **second arm** that proves the lever engaged at least once.
//
// The non-vacuity arm is keyed on a **public observable** that moves only when the lever fires — a
// `#[stats]`-style counter, a reduction count, a route tally — never on the driver's internal state.
// It is the lever author's job to expose such an observable; these helpers assert on it. Three shapes
// recur (all three are in the suite already — `dse_weight_rot_gate`, `btran_cost_model_oracle`,
// `presolve_roundtrip_gate` — these lift the shared core):
//
//   1. **Guard-only counter** — the cleanest. A counter is nonzero *only* when the lever is on
//      (`on > 0 && off == 0`). Use [`assert_lever_fired`]. Example: `dse_recomputes`.
//   2. **Counter shifts** — the metric is nonzero in both arms, but the lever moves it in a known
//      direction (`on > off`). Use [`assert_metric_strictly_greater`]. Example: `sparse_btran_count`
//      under the reroute. Aggregate over a sweep so it is robust, not seed-fragile.
//   3. **Structural reduction** — a presolve/model rule shrinks the problem on a fixture built to
//      trigger it (`reduced < original`). Use [`assert_strictly_reduced`]. Example: parallel-rows /
//      duplicate-column merge.
//
// **Make it robust, not seed-fragile.** A single random fixture may not trigger the lever; sum the
// observable over a sweep of fixtures/seeds and assert on the aggregate (the arm runs 40 trials
// and asserts the *total* sparse-route count rises), or hand-build a fixture that is guaranteed to
// trigger it (the presolve arms). A non-vacuity arm that itself flakes is worse than none.

/// **Non-vacuity, shape 1 (guard-only counter).** Assert the lever fired: the observable is strictly
/// positive with the lever ON and exactly zero with it OFF (so the counter is lever-only and ON vs OFF
/// genuinely differ). `on`/`off` are the counter values from the two arms; `what` names the lever.
///
/// This is the strongest non-vacuity proof — it pins both that the lever engaged (`on > 0`) and that
/// the OFF arm is a true control (`off == 0`), so the paired [`assert_same_optimum`] is comparing two
/// genuinely different executions.
#[track_caller]
pub fn assert_lever_fired(on: u64, off: u64, what: &str) {
    assert!(
        on > 0,
        "{what}: the lever did not fire (ON counter = 0) — the same-optimum gate would be vacuous \
         (ON ≡ OFF). Pick a fixture the lever actually engages on, or expose the right observable."
    );
    assert_eq!(
        off, 0,
        "{what}: the lever-OFF control recorded {off} (expected 0) — the counter is not lever-only, \
         so ON vs OFF do not cleanly differ on it. Use a guard-only counter or `assert_metric_strictly_greater`."
    );
}

/// **Non-vacuity, shape 2 (counter shifts).** Assert the lever moved the observable in the expected
/// direction: strictly greater with the lever ON than OFF, when the metric is naturally nonzero in
/// both arms (so [`assert_lever_fired`]'s `off == 0` control does not apply). Prefer aggregating
/// `on`/`off` over a *sweep* of fixtures/seeds and passing the totals, so one unlucky fixture does not
/// flake the arm. `what` names the lever + what the metric measures.
#[track_caller]
pub fn assert_metric_strictly_greater(on: u64, off: u64, what: &str) {
    assert!(
        on > off,
        "{what}: the lever did not move the metric (ON {on} ≤ OFF {off}) — the same-optimum gate would \
         be vacuous (ON ≡ OFF). Aggregate over more fixtures/seeds, or check the lever is wired on."
    );
}

/// **Non-vacuity, shape 3 (structural reduction).** Assert a problem-reducing lever (a presolve rule,
/// a duplicate merge) made the model strictly smaller along `dimension` on a fixture built to trigger
/// it — `reduced < original`. Use for levers whose engagement is a size change rather than a counter.
/// `dimension` names what shrank (e.g. `"rows"`, `"columns"`, `"nnz"`) for the failure message.
#[track_caller]
pub fn assert_strictly_reduced(reduced: usize, original: usize, dimension: &str) {
    assert!(
        reduced < original,
        "non-vacuity: the reducing lever left {dimension} unchanged ({reduced} = {original}) on a \
         fixture built to trigger it — the round-trip same-optimum gate would be vacuous. Build a \
         fixture the rule actually reduces, or confirm the rule is enabled."
    );
}

// ================================================================================================
// Checkout / cache resolution
//
// Worktrees live under the main checkout but do NOT carry its gitignored `tests/cache/`, and
// all our work happens in worktrees. So a naive `<crate>/tests/cache` probe misses every time,
// and a test that treats "instance absent" as "skip" then passes having asserted nothing — the
// vacuous-coverage failure that reported `12 tests run: 12 passed` while silently skipping 5 of
// 12 instances.
//
// This lived as THREE independent copies with three different behaviours (one honoured the
// override env var, two did not; one skipped, one panicked). That divergence is why it is here:
// the per-file version of this fix is exactly what failed to hold.
//
// The cache is test-OWNED — this crate's own `tests/cache/`, gitignored, populated by
// `examples/fetch_test_instances` from the public sources the instances have always come from
// (Netlib, Mészáros, MIPLIB). That fetcher is its only writer, which is what keeps the test
// suite self-contained: a checkout of this crate can fetch and run everything it needs.
//
// NOTE: `CARGO_MANIFEST_DIR` is correct and expected for *committed, in-crate* paths such as
// `tests/fixtures/` — those ship with every worktree. Only paths that escape the crate to reach
// the gitignored cache need this module.
// ================================================================================================

/// Explicit override for the test instance cache directory. Wins over every probed location.
pub const CACHE_DIR_ENV: &str = "EINHEIT_TEST_CACHE";

/// The root of the crate whose test binary compiled this module. That is `crates/einheit/` for
/// this crate's own tests, and `crates/einheit` when the umbrella crate's tests pull the module in
/// through a `#[path]` include — `CARGO_MANIFEST_DIR` is resolved per compiling crate. Every
/// derived path below therefore goes through [`repo_root`], which is the same directory from
/// either crate, so the cache is one directory however many test binaries probe it.
#[must_use]
pub fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The repo root of *this* checkout — the worktree, when running inside one.
#[must_use]
pub fn repo_root() -> PathBuf {
    crate_root().join("../..")
}

/// Where the test-owned cache lives under a checkout root, whichever crate is asking.
const CACHE_UNDER_REPO: &str = "crates/einheit/tests/cache";

/// The MAIN checkout's root, when `repo_root` is a linked worktree; `None` for a normal checkout.
///
/// A linked worktree's `.git` is a *file* reading `gitdir: <main>/.git/worktrees/<name>`; strip the
/// `worktrees/<name>` tail and the parent of `.git` is the main checkout. Pure filesystem, no
/// subprocess.
#[must_use]
pub fn main_checkout_root(repo_root: &std::path::Path) -> Option<PathBuf> {
    let dotgit = repo_root.join(".git");
    if !dotgit.is_file() {
        return None; // a normal checkout (`.git` is a dir), or no repo at all
    }
    let text = std::fs::read_to_string(&dotgit).ok()?;
    let gitdir = std::path::Path::new(text.strip_prefix("gitdir:")?.trim());
    let common = gitdir.parent()?.parent()?; // <main>/.git/worktrees/<name> -> <main>/.git
    Some(common.parent()?.to_path_buf())
}

/// The test-owned cache root when no override is set: `einheit-lp`'s `tests/cache/` (gitignored),
/// populated by `cargo run -p einheit --example fetch_test_instances`. Resolved from the repo
/// root, not the compiling crate's, so a test binary in another workspace crate reads the same
/// directory the fetcher writes.
#[must_use]
pub fn default_cache_root() -> PathBuf {
    repo_root().join(CACHE_UNDER_REPO)
}

/// Every directory that may hold `<cache-root>/<sub>`, most explicit first: the
/// `EINHEIT_TEST_CACHE` override, this checkout's own cache, then the main checkout's (a
/// worktree does not carry the gitignored cache, so the main checkout is where a single
/// `fetch_test_instances` run is shared across every worktree of the family).
#[must_use]
pub fn cache_dirs(sub: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(explicit) = std::env::var_os(CACHE_DIR_ENV) {
        dirs.push(PathBuf::from(explicit).join(sub));
    }
    dirs.push(default_cache_root().join(sub));
    if let Some(main_root) = main_checkout_root(&repo_root()) {
        dirs.push(main_root.join(CACHE_UNDER_REPO).join(sub));
    }
    dirs
}

/// Locate `<cache-root>/<sub>/<name>`, or `None` when no probed location has it.
///
/// Callers decide what absence means. A gate carrying a coverage claim must treat it as a
/// FAILURE, never a skip — see `EINHEIT_GATE_REQUIRE_INSTANCES` and `just refactor-gate-cert`.
#[must_use]
pub fn find_in_cache(sub: &str, name: &str) -> Option<PathBuf> {
    cache_dirs(sub)
        .into_iter()
        .map(|d| d.join(name))
        .find(|p| p.is_file())
}

/// Locks `target/test-load.lock` for the rest of this test process, before a test builds a plugin
/// into `target` with a nested `cargo build` and then loads, copies or runs the library.
///
/// nextest runs every test in a process of its own, and the tests that build into one target
/// directory build it at the same time. Cargo serializes the builds, but a build that finds the
/// library out of date replaces it by removing the file and linking the new one, so another
/// process opening the library in between finds no file. Held from before the build until the
/// process exits, the lock keeps every other build of the same target out of this test's use of
/// the library. A process takes it once per directory: a second `flock` from the same process on a
/// new descriptor would wait for itself.
pub fn hold_plugin_target(target: &Path) {
    use std::collections::HashMap;
    use std::fs::{File, OpenOptions};
    use std::sync::{Mutex, OnceLock};
    static HELD: OnceLock<Mutex<HashMap<PathBuf, File>>> = OnceLock::new();
    let mut held = HELD
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if held.contains_key(target) {
        return;
    }
    std::fs::create_dir_all(target).expect("the plugin's target directory");
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(target.join("test-load.lock"))
        .expect("the lock file opens");
    lock.lock().expect("the lock is taken");
    held.insert(target.to_path_buf(), lock);
}
