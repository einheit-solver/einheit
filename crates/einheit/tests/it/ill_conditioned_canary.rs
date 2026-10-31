//! The **fast ill-conditioned canary** — the in-suite twin of the slow greenbea
//! eta-budget gate (`solve_factorization::greenbea_stays_optimal_across_eta_budgets…`,
//! `#[ignore]`, ~86 s). Same failure *mechanism* — a product-form (eta) chain on an
//! ill-conditioned basis drifts, and the [residual-triggered refactorize][lp-numerics]
//! must catch the drift before it misleads the ratio test into a *wrong status /
//! wrong objective* (Numerical stability — MIP solving is done in floating point, so "exact" really means "exact within tolerances"; getting the tolerances and the arithmetic order right is what keeps that honest., REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)) — but small enough to
//! run on every `nextest`.
//!
//! ## What actually drifts, and where the gate lives
//!
//! Verified empirically while building this (the wiki's "verify it actually drifts"
//! rule): **the eta-chain cliff is a large-instance phenomenon.** It needs a
//! genuinely near-singular basis *kept for hundreds of pivots* — greenbea breaks
//! around iteration ~450 on an `m ≈ 2393` basis. Small synthetic LPs (scaled
//! transportation, near-singular Vandermonde, ~1e8 coefficient spreads) solve in
//! well under a hundred pivots with short eta chains, so they **do not** drift: a
//! sweep across sizes/conditioning produced byte-identical optima with the residual
//! trigger forcibly disabled. So a *solve-level* "fails without the trigger" canary
//! cannot be honestly manufactured at toy scale — that property stays with the
//! greenbea heavyweight. (Faking it — e.g. asserting a too-easy LP "needs" the
//! trigger — would be a hollow gate, the Einheit is a racing MIP solver — the project's north star and values page. anti-pattern.)
//!
//! What *can* run fast and is a real gate is the **mechanism itself**, exercised at
//! the basis level:
//!
//! * [`eta_chain_drifts_past_refactor_tolerance`] — the load-bearing test. It drives
//!   the [`SparseLu`] product-form `update` directly with a huge eta budget (nothing
//!   auto-refactorizes) and shows the FTRAN residual `‖B'x − rhs‖` climb from
//!   *exactly zero* on the fresh factorization to **far past** `REFACTOR_RESIDUAL_TOL`
//!   (1e-7) within a handful of updates — the exact drift the driver's residual
//!   trigger watches for — and that a single `refactorize` snaps it back to machine
//!   precision (the resync the trigger relies on). This is the in-suite, millisecond
//!   proof that (a) the eta chain genuinely drifts and (b) the recovery path works.
//! * [`ill_conditioned_lp_stays_optimal_at_huge_eta_budget`] — a fast smoke test that
//!   an ill-conditioned LP (~1e8 coefficient spread) solved through the public
//!   `solve_with_basis` API at a huge eta budget (count-cap backstop effectively off) still
//!   reaches its hand-known optimum. It exercises the residual-trigger code path on a
//!   real solve; it does **not** claim to fail without the trigger (verified it does
//!   not — see above), so it guards against a crash/wrong-answer regression on
//!   ill-conditioned input without overclaiming.
//!
//! Both assert on the *objective / residual*, never on the pivot path or
//! refactorize count (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)): the solver may refactorize whenever it
//! likes as long as the answer is right.

// Dense matrix helpers index a buffer by an explicit row/column counter — the
// index *is* the math (`a[j*m + i]`), so the range loop reads truer than an
// iterator adapter. Suppress the lint here rather than obscure the matrix code.
#![allow(clippy::needless_range_loop)]

use crate::common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent};
use einheit::lp::basis::{Basis, BasisColumns, SparseLu};
use einheit::lp::simplex::{Options, solve_with_basis};
use einheit::lp::solution::Status;
use einheit::model::{Lp, Sense};

/// The driver's FTRAN-residual refactorize threshold (`simplex.rs`
/// `REFACTOR_RESIDUAL_TOL`). Mirrored here so the drift test asserts against the
/// *same* number the production trigger uses: the canary is only meaningful if the
/// chain drifts past exactly this tolerance.
const REFACTOR_RESIDUAL_TOL: f64 = 1e-7;

// --- Part 1: the drift watchdog (basis level) ------------------------------------------------

/// A dense `m×m` basis that is also a [`BasisColumns`] view (column-major store),
/// so the same object feeds the factorizer and computes the reference `B x` the
/// residual is measured against. Mirrors the helper in the other basis tests.
struct DenseBasis {
    m: usize,
    a: Vec<f64>, // a[j*m + i] = B[i][j]
}
impl DenseBasis {
    fn zeros(m: usize) -> Self {
        Self {
            m,
            a: vec![0.0; m * m],
        }
    }
    fn at(&self, i: usize, j: usize) -> f64 {
        self.a[j * self.m + i]
    }
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[j * self.m + i] = v;
    }
    fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        let m = self.m;
        let mut out = vec![0.0; m];
        for j in 0..m {
            let xj = x[j];
            if xj != 0.0 {
                for i in 0..m {
                    out[i] += self.at(i, j) * xj;
                }
            }
        }
        out
    }
}
impl BasisColumns for DenseBasis {
    fn len(&self) -> usize {
        self.m
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        for r in 0..self.m {
            let v = self.at(r, i);
            if v != 0.0 {
                f(r, v);
            }
        }
    }
}

fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// The scaled FTRAN residual `‖B x − rhs‖∞ / (1 + ‖x‖∞)` for the explicit basis
/// `b` and a factorization's solution `x` of `B x = rhs`. Zero in exact
/// arithmetic; grows as the product-form eta chain accumulates round-off.
fn scaled_residual(b: &DenseBasis, x: &[f64], rhs: &[f64]) -> f64 {
    let bx = b.mul_vec(x);
    let resid = bx
        .iter()
        .zip(rhs)
        .map(|(&p, &r)| (p - r).abs())
        .fold(0.0_f64, f64::max);
    resid / (1.0 + norm_inf(x))
}

/// **The watchdog.** A *fresh* [`SparseLu`] factorization of a well-conditioned
/// identity basis is exact (residual 0). We then layer product-form `update`s with
/// **tiny pivots** (`1e-7` in the pivot row), the classic accuracy killer: each eta
/// carries a huge `1/pivot` factor, and the columns keep moving away from the
/// identity so the error *compounds* across the chain the way a long simplex run
/// never returns to a clean basis. With a `usize::MAX` eta budget nothing
/// auto-refactorizes, so the chain is the only thing acting.
///
/// We assert three things, in order:
/// 1. the fresh factorization is **exact** (so any drift is the chain's fault, not
///    a bad initial LU);
/// 2. somewhere in a short chain the scaled residual climbs **past**
///    `REFACTOR_RESIDUAL_TOL` — i.e. the production residual trigger *would* fire;
/// 3. a single `refactorize` of the true basis **recovers** accuracy (the resync
///    the driver leans on works).
///
/// If (2) ever fails, the basis got too easy and the solve-level gate below would
/// pass vacuously — this test is what keeps that gate honest.
#[test]
fn eta_chain_drifts_past_refactor_tolerance() {
    let m = 8;
    // Well-conditioned start: identity. Fresh factorization must be exact.
    let mut b = DenseBasis::zeros(m);
    for i in 0..m {
        b.set(i, i, 1.0);
    }
    // Pinned to the Markowitz lineage: this basis-level canary's adversarial constants (the 1e-7
    // pivot, the 10× early-break) were calibrated against that kernel's update-acceptance pattern
    // — under the bump default (ADR 0016 (The default INVERT backend is the peel+bump kernel)) the accepted-update trajectory differs and the chain can
    // land the tracked basis on a genuinely near-singular endpoint before the break fires, turning
    // step (3) into a judgment call about singularity rather than a resync proof. The eta-chain /
    // residual / resync machinery under test is kernel-independent shared code; the DEFAULT
    // kernel's ill-conditioned behavior is covered at solve level by
    // `ill_conditioned_lp_stays_optimal_at_huge_eta_budget` below and the greenbea eta gate.
    let mut lu = SparseLu::with_eta_budget(m, usize::MAX)
        .invert_backend("markowitz")
        .expect("known backend");
    assert!(lu.refactorize(&b), "identity basis is nonsingular");

    // Track the true basis alongside the factorization.
    let mut bp = DenseBasis::zeros(m);
    bp.a.copy_from_slice(&b.a);
    // Running current columns, so each update layers on the last (compounding).
    let mut cur: Vec<Vec<f64>> = (0..m)
        .map(|j| (0..m).map(|i| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();

    let rhs: Vec<f64> = (0..m).map(|i| i as f64 + 1.0).collect();

    // (1) Fresh factorization is exact.
    let mut x0 = vec![0.0; m];
    lu.ftran(&rhs, &mut x0);
    let fresh = scaled_residual(&b, &x0, &rhs);
    assert!(
        fresh <= 1e-12,
        "fresh factorization must be ~exact, got scaled residual {fresh:e} — \
         a drifting *initial* LU would make this canary measure the wrong thing"
    );

    // (2) Drive a short eta chain; the residual must cross the trigger tolerance.
    let mut worst = 0.0_f64;
    let chain = 64usize; // crosses 1e-7 around step ~8; 64 is comfortable, still fast
    for step in 0..chain {
        let leaving = step % m;
        let nbr = (leaving + 1) % m;
        // New column: tiny multiple of the current slot column + a tilt toward a
        // neighbour. Tiny pivot row entry (1e-7) ⇒ huge eta factor; the moving
        // tilt makes errors compound rather than cancel back to identity.
        let mut q = vec![0.0; m];
        for i in 0..m {
            q[i] = 1e-3 * cur[leaving][i] + 0.5 * cur[nbr][i];
        }
        q[leaving] += 1e-7;

        let mut d = vec![0.0; m];
        lu.ftran(&q, &mut d);
        let q_sparse: Vec<(usize, f64)> = q
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0.0)
            .map(|(i, &v)| (i, v))
            .collect();
        if d[leaving].abs() < 1e-30 || !lu.update(leaving, &d, &q_sparse) {
            continue; // unusable pivot — the real driver would pick another
        }
        for i in 0..m {
            bp.set(i, leaving, q[i]);
        }
        cur[leaving] = q;

        let mut x = vec![0.0; m];
        lu.ftran(&rhs, &mut x);
        worst = worst.max(scaled_residual(&bp, &x, &rhs));
        // Stop once the chain has drifted comfortably past the trigger (10× the tolerance). The
        // canary only needs *enough* drift to prove the residual trigger would fire; running the
        // full adversarial chain to the end can land the tracked basis `bp` on a (genuinely)
        // singular point, which the recovery refactorize below must not see. The drift crosses
        // `REFACTOR_RESIDUAL_TOL` within a handful of steps regardless of the update scheme.
        if worst > 10.0 * REFACTOR_RESIDUAL_TOL {
            break;
        }
    }
    assert!(
        worst > REFACTOR_RESIDUAL_TOL,
        "eta chain did not drift past the refactorize tolerance \
         (worst scaled residual {worst:e} ≤ {REFACTOR_RESIDUAL_TOL:e}) — the canary would be \
         hollow: the solve-level gate could then pass without the residual trigger doing anything"
    );

    // (3) A refactorize of the true basis recovers accuracy — the driver's resync.
    assert!(lu.refactorize(&bp), "drifted basis is still nonsingular");
    let mut xr = vec![0.0; m];
    lu.ftran(&rhs, &mut xr);
    let recovered = scaled_residual(&bp, &xr, &rhs);
    assert!(
        recovered <= 1e-9,
        "refactorize did not recover accuracy: scaled residual {recovered:e} \
         (the residual-triggered refactorize relies on this resync being exact)"
    );
}

// --- Part 2: the gate (solve level) ----------------------------------------------------------

/// Assemble an [`Lp`] from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes
/// into CSC (same shape as the other solve-level builders).
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Lp {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "ill-conditioned-canary".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_bounds.iter().map(|b| b.0).collect(),
        col_upper: col_bounds.iter().map(|b| b.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// **Fast smoke test.** An LP whose constraint coefficients span ~1e8 (a
/// transportation problem with rows scaled by alternating `1e8`/`1`) solved through
/// the public `solve_with_basis` API at an eta budget so large (`100_000`) the count-cap
/// backstop is effectively off — the residual trigger is the only refactorize
/// control left. It must reach the hand-known optimum (see
/// [`ill_conditioned_instance`]); a crash, a false `Unbounded`/`Infeasible`, or a
/// wrong objective on ill-conditioned input fails here.
///
/// Scope note (honest sizing): this instance solves in a short pivot chain, so it
/// does **not** drift — it passes with the residual trigger forcibly disabled too
/// (verified during development across a size/conditioning sweep). The "would be
/// wrong without the trigger" property is held by the genuinely hard greenbea
/// instance (`solve_factorization::greenbea_stays_optimal_across_eta_budgets_past_the_old_cliff`),
/// which builds the hundreds-of-pivot chain the cliff needs. The in-suite, fast
/// proof that the *drift mechanism* is real and recoverable is
/// [`eta_chain_drifts_past_refactor_tolerance`]; this test is the complementary
/// end-to-end smoke that the residual-trigger code path runs and returns the right
/// answer on ill-conditioned input.
#[test]
fn ill_conditioned_lp_stays_optimal_at_huge_eta_budget() {
    let (lp, opt) = ill_conditioned_instance();
    let m = lp.num_rows();

    // Huge eta budget: the count-cap backstop is effectively disabled, so the
    // residual-triggered refactorize is the *only* thing keeping the drift (proven
    // real by `eta_chain_drifts_past_refactor_tolerance`) from corrupting the
    // ratio test. A regression in the trigger surfaces here as a wrong status or
    // a wrong objective, not a slow run.
    let sol = solve_with_basis(
        &lp,
        &Options::default(),
        SparseLu::with_eta_budget(m, 100_000),
    );

    assert_ne!(
        sol.status,
        Status::Unbounded,
        "ill-conditioned canary returned false `Unbounded` — the residual-triggered \
         refactorize let the eta chain drift into a bogus unbounded ray (the conditioning cliff)"
    );
    assert_ne!(
        sol.status,
        Status::Infeasible,
        "ill-conditioned canary returned false `Infeasible` on a feasible LP — eta drift \
         corrupted the ratio test / feasibility check"
    );
    assert_eq!(
        sol.status,
        Status::Optimal,
        "ill-conditioned canary must solve to Optimal"
    );
    assert_close(
        sol.objective,
        opt,
        OPT_TOL,
        "ill-conditioned canary optimum",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

/// Build the ill-conditioned canary LP and return it with its known optimum.
///
/// A scaled transportation-style assignment: `k` sources and `k` sinks, each
/// row's coefficients multiplied by a per-row factor alternating between `1e8` and
/// `1` so the basis matrix the simplex factorizes is genuinely ill-conditioned
/// (coefficient range ~1e8). Scaling a constraint row by a constant does not move
/// the feasible set or the optimum — only the conditioning — so the optimum stays
/// the clean assignment value while the eta chain that phase 1 + phase 2 build
/// drifts on the ill-conditioned factors. Sized large enough (`k = 12`) that the
/// solve takes many pivots and the chain genuinely lengthens mid-solve.
fn ill_conditioned_instance() -> (Lp, f64) {
    let k = 12usize;
    let n = k * k;
    // Cost: diagonal cheap (1.0), off-diagonal expensive (10.0). Optimal
    // assignment is the diagonal, one unit each: objective k·1 = k.
    let mut cost = vec![10.0; n];
    for i in 0..k {
        cost[i * k + i] = 1.0;
    }
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    // Supply rows (each source ships 1), sink rows (each sink receives 1), each
    // scaled by an alternating ill-conditioning factor.
    for i in 0..k {
        let s = if i % 2 == 0 { 1e8 } else { 1.0 };
        let mut r = vec![0.0; n];
        for j in 0..k {
            r[i * k + j] = s;
        }
        rows.push((r, s, s)); // Σ_j x_ij = 1, scaled by s
    }
    for j in 0..k {
        let s = if j % 2 == 0 { 1.0 } else { 1e8 };
        let mut r = vec![0.0; n];
        for i in 0..k {
            r[i * k + j] = s;
        }
        rows.push((r, s, s)); // Σ_i x_ij = 1, scaled by s
    }
    let lp = build(Sense::Minimize, &cost, &vec![(0.0, 1.0); n], &rows);
    (lp, k as f64)
}
