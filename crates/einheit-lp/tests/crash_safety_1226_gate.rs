//! **#1226 crash-safety — the bounded repair + the pre-loop resource cap, correctness gate.**
//!
//! The #1203 primal crash can leave the solve with a singular basis two ways, and before #1226 each
//! could run *past the resource cap*:
//!
//! 1. **Startup** — the crash basis is singular the moment it is factorized. Fixed by abandoning it
//!    to the all-logical (all-slack) start (`crash_abandoned`), a cheap plain-primal solve — no #322
//!    exact repair at all. (Gated end-to-end below and in [`start_crash_gate`].)
//! 2. **Mid-solve** — the crash basis factorizes fine at startup but a later refactorize goes
//!    singular, invoking the #322 exact rank-completion repair ([`Basis::dependent_pivots`]). That
//!    exact elimination is O(m³) and was **unbounded by `max_iters`/`time_limit`** (seymour-class node
//!    LPs: ~40–100 s past a 5 s cap). This is not a crash quirk — the same repair path is reachable
//!    from *every* driver on a big enough LP, so bounding it is fixing the resource-cap contract.
//!
//! The fix threads the solve's resource `deadline` into `dependent_pivots`: reached, the analysis
//! returns `None` and the driver stops with the resource-limit status, exactly like an unrepairable
//! singular. The bound is **invisible unless it bites** — a `None` deadline (a library caller with no
//! limit) or one never reached returns the byte-identical result of the unbounded search, so the
//! shipped carry is untouched (the broad-9 `refactor-gate` proves whole-solve byte-identity).
//!
//! A third defect #1226 fixes is a pure contract bug independent of the crash: `hit_resource_limit`
//! was consulted **only at the simplex-loop tops**, so a solve whose cap is spent during the pre-loop
//! setup (crash construction / factorize / abandon) was not honored until the loops ran. The pre-loop
//! check restores the contract on that path.
//!
//! The Status taxonomy deliberately collapses the time cap and the iteration cap into one
//! `IterationLimit` ("resource cap hit, no answer") — a distinct `TimeLimit` is tracked as a
//! follow-up in #1229, not this gate.

mod common;

use std::time::{Duration, Instant};

use common::fixture;
use einheit_lp::basis::{Basis, BasisColumns, SparseLu};
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Driver, Options, PresolveMode, solve};
use einheit_lp::solution::Status;

/// A minimal **rank-deficient** `m×m` basis that also serves as its own [`BasisColumns`] view — the
/// deterministic singular basis the repair analysis runs on. Column-major dense, like the
/// `basis_factorization` helper.
struct RankDeficientBasis {
    m: usize,
    /// `a[j*m + i]` is `B[i][j]`.
    a: Vec<f64>,
}

impl RankDeficientBasis {
    /// Identity columns `e_0..e_{m-2}` plus a **duplicate** last column (`e_{m-2}` again): row `m-1`
    /// is never covered (a missing row) and the last two columns are dependent (one redundant), so
    /// the basis is exactly rank-`(m-1)` — deficiency 1, the smallest non-trivial singular basis.
    fn duplicate_last_column(m: usize) -> Self {
        assert!(m >= 2);
        let mut b = Self {
            m,
            a: vec![0.0; m * m],
        };
        for j in 0..m - 1 {
            b.a[j * m + j] = 1.0; // column j = e_j
        }
        b.a[(m - 1) * m + (m - 2)] = 1.0; // last column = e_{m-2} (duplicate of column m-2)
        b
    }
}

impl BasisColumns for RankDeficientBasis {
    fn len(&self) -> usize {
        self.m
    }
    fn column(&self, j: usize, f: &mut dyn FnMut(usize, f64)) {
        for i in 0..self.m {
            let v = self.a[j * self.m + i];
            if v != 0.0 {
                f(i, v);
            }
        }
    }
}

/// **The heart of #1226 — the deadline bound on the exact repair.** On a genuinely rank-deficient
/// basis the analysis returns a non-empty pivot set; an already-expired deadline makes it bail
/// (`None`, so the driver stops with the resource-limit status); and a deadline that is armed but
/// never reached returns the **byte-identical** set the unbounded (`None`) search returns — the bound
/// is invisible unless it bites. This is the deterministic, instance-free proof of the property the
/// broad-9 wedge (seymour/uct-subprob) exercises with real timing.
#[test]
fn bounded_repair_bails_on_an_expired_deadline_and_is_invisible_otherwise() {
    let b = RankDeficientBasis::duplicate_last_column(6);
    let mut lu = SparseLu::new(b.m);
    assert!(
        !lu.refactorize(&b),
        "the duplicate-column basis must factor SINGULAR — otherwise this gate is vacuous"
    );

    // Unbounded (no deadline): the exact analysis completes and finds the rank deficiency.
    let unbounded = lu
        .dependent_pivots(&b, None)
        .expect("no deadline must never bail");
    assert!(
        !unbounded.is_empty(),
        "a rank-deficient basis must yield at least one rank-completion pivot (non-vacuity)"
    );

    // Already expired: the analysis bails at the loop top and reports no completion (`None`), which
    // the driver treats exactly like an unrepairable singular (→ resource-limit status).
    let expired = Instant::now() - Duration::from_secs(1);
    assert!(
        lu.dependent_pivots(&b, Some(expired)).is_none(),
        "an expired deadline must make the exact repair BAIL (None), not run to completion"
    );

    // Armed but far in the future: never reached, so the result is byte-identical to the unbounded
    // search — the deadline check costs nothing observable when it does not bite.
    let far = Instant::now() + Duration::from_secs(3600);
    let not_reached = lu
        .dependent_pivots(&b, Some(far))
        .expect("a future deadline is never reached, so the analysis completes");
    assert_eq!(
        not_reached, unbounded,
        "a deadline that never fires must yield the byte-identical pivot set of the unbounded search"
    );
}

/// **The pre-loop resource-cap contract (#1226 defect 3).** A solve whose resource cap is already
/// spent before the simplex loops must stop with the resource-limit status having done no iterations
/// — on both the plain path and the crash path (whose construction/factorize runs entirely in the
/// pre-loop setup). `max_iters == 0` is the deterministic, timing-free way to present an exhausted cap
/// at the pre-loop check.
#[test]
fn resource_cap_is_honored_before_the_simplex_loops() {
    let lp = parse_mps(&fixture("afiro.mps")).expect("parse afiro");

    let plain = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            max_iters: 0,
            ..Options::default()
        },
    );
    assert_eq!(
        plain.status,
        Status::IterationLimit,
        "an exhausted iteration cap must stop the plain solve at the resource-limit status"
    );
    assert_eq!(
        plain.iters, 0,
        "no simplex iteration may run once the cap is spent"
    );

    // The crash path constructs + factorizes its basis in the pre-loop setup; the same exhausted cap
    // must stop it there too (the contract bug the pre-loop check restores — without it the cap was
    // consulted only at a loop top the setup never reached in this configuration).
    let crashed = solve(
        &lp,
        &Options {
            driver: Driver::Primal,
            presolve: PresolveMode::Off,
            start_crash: true,
            max_iters: 0,
            ..Options::default()
        },
    );
    assert_eq!(
        crashed.status,
        Status::IterationLimit,
        "an exhausted cap must stop the crash path in its pre-loop setup, not run the loops"
    );
    assert_eq!(
        crashed.iters, 0,
        "no simplex iteration may run once the cap is spent"
    );
}

// --- End-to-end wedge instances (local cache only; `#[ignore]`'d for CI) ----------------------
//
// The seymour / uct-subprob node LPs are large MIPLIB relaxations in the gitignored benchmark cache,
// not vendored fixtures — so this end-to-end proof is `#[ignore]`'d and run locally with
// `--run-ignored`. It pins the two wedge shapes the fix targets: seymour is the STARTUP-singular
// crash (abandoned to all-logical, Optimal, fast), uct-subprob is the MID-SOLVE singular repair
// (bounded by the deadline, terminates well under the pre-#1226 ~40 s wedge).

/// The node-LP cache dir, resolving the main checkout when we run inside a linked worktree (which does
/// not carry the gitignored `benchmarks/cache/`).
fn node_lp_cache() -> Option<std::path::PathBuf> {
    use std::path::{Path, PathBuf};
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let direct = repo_root.join("benchmarks/cache/node-lp-work");
    if direct.exists() {
        return Some(direct);
    }
    // Linked worktree: `.git` is a file `gitdir: <main>/.git/worktrees/<name>`.
    let dotgit = repo_root.join(".git");
    let text = std::fs::read_to_string(&dotgit).ok()?;
    let gitdir = Path::new(text.strip_prefix("gitdir:")?.trim());
    let main_root = gitdir.parent()?.parent()?.parent()?;
    let via_main = main_root.join("benchmarks/cache/node-lp-work");
    via_main.exists().then_some(via_main)
}

#[test]
#[ignore = "reads the local benchmark cache (seymour/uct-subprob node LPs are not vendored fixtures)"]
fn wedge_instances_are_bounded_under_bare_start_crash() {
    let Some(cache) = node_lp_cache() else {
        panic!(
            "#1226 wedge gate: node-LP cache (benchmarks/cache/node-lp-work) not found — \
             generate it with benchmarks/node_lp_gen.py before running this ignored gate"
        );
    };
    let crash_opts = |secs: f64| Options {
        driver: Driver::Primal,
        presolve: PresolveMode::Off,
        start_crash: true,
        time_limit: Some(secs),
        ..Options::default()
    };

    // seymour: the crash basis is singular at STARTUP → abandoned to the all-logical start, then a
    // plain primal solves it to the true optimum, fast (no O(m³) repair).
    let seymour = parse_mps(
        &std::fs::read_to_string(cache.join("seymour_root.mps")).expect("read seymour_root.mps"),
    )
    .expect("parse seymour_root");
    let sol = solve(&seymour, &crash_opts(120.0));
    assert_eq!(
        sol.status,
        Status::Optimal,
        "seymour: the startup-singular crash must abandon to all-logical and solve to optimum"
    );
    assert!(
        sol.crash_abandoned,
        "seymour: the singular crash basis must be abandoned (crash_abandoned)"
    );
    assert_eq!(
        sol.singular_repairs, 0,
        "seymour: abandon means the O(m³) exact repair is never paid"
    );

    // uct-subprob: the crash factorizes fine at startup but a MID-SOLVE refactorize goes singular,
    // invoking the exact repair — which the deadline now BOUNDS. Under a 5 s cap it must terminate at
    // the resource-limit status well under the pre-#1226 ~40 s wedge.
    let uct = parse_mps(
        &std::fs::read_to_string(cache.join("uct-subprob_root.mps"))
            .expect("read uct-subprob_root.mps"),
    )
    .expect("parse uct-subprob_root");
    let t0 = Instant::now();
    let sol = solve(&uct, &crash_opts(5.0));
    let elapsed = t0.elapsed();
    assert_eq!(
        sol.status,
        Status::IterationLimit,
        "uct-subprob: the bounded mid-solve repair must stop at the resource-limit status"
    );
    assert!(
        elapsed < Duration::from_secs(30),
        "uct-subprob: the deadline must BOUND the O(m³) repair — took {elapsed:?}, well under the \
         ~40 s pre-#1226 wedge but this exceeded the 30 s ceiling (the bound did not bite)"
    );
}
