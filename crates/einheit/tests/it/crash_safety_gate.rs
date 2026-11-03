//! **crash-safety — the bounded repair + the pre-loop resource cap, correctness gate.**
//!
//! The primal crash can leave the solve with a singular basis two ways, and before each
//! could run *past the resource cap*:
//!
//! 1. **Startup** — the crash basis is singular the moment it is factorized. Fixed by abandoning it
//!    to the all-logical (all-slack) start (`crash_abandoned`), a cheap plain-primal solve — no
//!    exact repair at all. (Gated end-to-end below and in [`start_crash_gate`].)
//! 2. **Mid-solve** — the crash basis factorizes fine at startup but a later refactorize goes
//!    singular, invoking the exact rank-completion repair ([`Basis::dependent_pivots`]). That
//!    exact elimination is O(m³) and was **unbounded by `max_iters`/`time_limit`** (seymour-class node
//!    LPs: ~40–100 s past a 5 s cap). This is not a crash quirk — the same repair path is reachable
//!    from *every* driver on a big enough LP, so bounding it is fixing the resource-cap contract.
//!    **The bound is gated by [`bounded_repair_bails_on_an_expired_deadline_and_is_invisible_otherwise`]
//!    and nowhere else** — that arm is deterministic and instance-free, and is the whole of this
//!    file's repair coverage. No end-to-end arm can carry it: doing so would require an instance
//!    that is still pathologically slow, which is a property of the instance, not of the contract
//!
//!
//! The fix threads the solve's resource `deadline` into `dependent_pivots`: reached, the analysis
//! returns `None` and the driver stops with the resource-limit status, exactly like an unrepairable
//! singular. The bound is **invisible unless it bites** — a `None` deadline (a library caller with no
//! limit) or one never reached returns the byte-identical result of the unbounded search, so the
//! shipped carry is untouched (the broad-9 `refactor-gate` proves whole-solve byte-identity).
//!
//! A third defect fixes is a pure contract bug independent of the crash: `hit_resource_limit`
//! was consulted **only at the simplex-loop tops**, so a solve whose cap is spent during the pre-loop
//! setup (crash construction / factorize / abandon) was not honored until the loops ran. The pre-loop
//! check restores the contract on that path.
//!
//! The Status taxonomy deliberately collapses the time cap and the iteration cap into one
//! `IterationLimit` ("resource cap hit, no answer") — a distinct `TimeLimit` is tracked as a
//! follow-up in, not this gate.

use crate::common;

use std::time::{Duration, Instant};

use common::fixture;
use einheit::lp::basis::{Basis, BasisColumns, SparseLu};
use einheit::lp::simplex::{Driver, Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;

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

/// **The heart of — the deadline bound on the exact repair.** On a genuinely rank-deficient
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

/// **The pre-loop resource-cap contract (defect 3).** A solve whose resource cap is already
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

// --- End-to-end crash-path plumbing (local cache only; `#[ignore]`'d for CI) -------------------
//
// The seymour / uct-subprob node LPs are large MIPLIB relaxations in the gitignored benchmark cache,
// not HiGHS's fixtures — so this end-to-end arm is `#[ignore]`'d and run locally with
// `--run-ignored`.
//
// **What this arm is, and is not.** It is integration plumbing for the crash path on large
// real node LPs: the crash constructs a basis, the solve reaches the true optimum, and the
// startup-singular case abandons. It is **NOT** coverage of the deadline bound — that lives in
// the deterministic mechanism arm above and cannot be carried here.
//
// It used to assert that uct-subprob stopped at the resource-limit status under a 5 s cap, on the
// premise that its mid-solve repair wedged for ~40 s. That assertion was **never true on the tree
// that shipped it**: run at 873419d0, the commit that introduced this gate, it fails with the
// identical `left: Optimal, right: IterationLimit` it fails with today. That commit's own fix un-wedged the
// instance before the gate reached main, and the hard tier's absence from PR CI let it land red. It
// pinned a SYMPTOM of one instance's incidental slowness; when the slowness went, the assertion had
// nothing left to describe. Re-pointed at what is unconditionally true instead.

/// The node-LP cache dir, resolving the main checkout when we run inside a linked worktree (which
/// does not carry the gitignored test cache). Resolution lives in `common`.
fn node_lp_cache() -> Option<std::path::PathBuf> {
    common::cache_dirs("node-lp-work")
        .into_iter()
        .find(|d| d.exists())
}

#[test]
#[ignore = "reads the local benchmark cache (seymour/uct-subprob node LPs are not HiGHS's fixtures)"]
fn crash_path_holds_the_optimum_on_the_large_node_lps() {
    let Some(cache) = node_lp_cache() else {
        panic!(
            "wedge gate: node-LP cache not found — run `cargo run -p einheit \
             --example fetch_test_instances` before running this ignored gate"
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

    // uct-subprob: the crash factorizes fine at startup AND stays non-singular through the solve,
    // so the exact repair is never entered (`singular_repairs == 0` with an Optimal status — the two
    // together, because the counter increments only on a repair that SUCCEEDS and so reads 0 both
    // when no repair ran and when one ran and bailed). What is unconditionally true here is that the
    // crash path reaches the true optimum, and the oracle for "true" is the same instance solved
    // WITHOUT the crash.
    let uct = parse_mps(
        &std::fs::read_to_string(cache.join("uct-subprob_root.mps"))
            .expect("read uct-subprob_root.mps"),
    )
    .expect("parse uct-subprob_root");
    let t0 = Instant::now();
    let crashed = solve(&uct, &crash_opts(120.0));
    let elapsed = t0.elapsed();
    let plain = solve(
        &uct,
        &Options {
            driver: Driver::Primal,
            presolve: PresolveMode::Off,
            time_limit: Some(120.0),
            ..Options::default()
        },
    );

    // NON-VACUITY, and it is the point: assert the crash was ENTERED, not merely that the answer
    // looked right. Without this the arm passes unchanged if the crash silently stops constructing
    // anything — the plain path would still reach the optimum and nothing would notice.
    assert!(
        crashed.crash_seated > 0,
        "uct-subprob: the crash seated no columns — this arm exercised no crash path at all"
    );
    assert_eq!(
        crashed.status,
        Status::Optimal,
        "uct-subprob: the crash path must reach a proven optimum"
    );
    assert_eq!(
        plain.status,
        Status::Optimal,
        "uct-subprob: the no-crash oracle must reach a proven optimum"
    );
    // The crash may land a different optimal vertex, so compare the OBJECTIVE and feasibility, never
    // the point (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). `Relative` because this is a large-magnitude MIPLIB relaxation.
    common::assert_same_optimum(
        "uct-subprob",
        &uct,
        &plain,
        &crashed,
        common::FeasBand::Relative,
    );
    assert!(
        elapsed < Duration::from_secs(60),
        "uct-subprob: the crash solve took {elapsed:?} — it completes in ~1 s on the shipped carry, \
         so this is a real slowdown, not the pre-wedge (whose bound is gated deterministically \
         by bounded_repair_bails_on_an_expired_deadline_and_is_invisible_otherwise)"
    );
}
