//! Correctness net for the **basis-factorization rewrite** (sparse LU replacing
//! the dense `B⁻¹`, milestone 3 — see Basis factorization — the inner-loop bottleneck of the einheit-lp: every simplex iteration solves against the factorized basis., ADR 0002 (Pluggable strategies)).
//!
//! These tests drive the factorization *through the public `solve()` API*, so
//! they hold whatever the factorization is — dense `B⁻¹` today, sparse LU after
//! the rewrite. They are the guard that the perf rewrite cannot silently change
//! an answer (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)): a faster wrong objective is the one regression we
//! never ship.
//!
//! What they stress, beyond the existing known-optima suite:
//!
//! * **Forced refactorize** — LPs whose solve takes enough pivots that the
//!   periodic resync / refactorize fires many times; the reported optimum must
//!   stay correct across that factorization churn (LP numerics — how the einheit-lp stays accurate, the engine-specific application of general numerical-stability practice. refactorize
//!   gate).
//! * **Ill-conditioned coefficients** — bases whose entries span many orders of
//!   magnitude, where threshold pivoting earns its keep; the optimum must still
//!   be hit (Numerical stability — MIP solving is done in floating point, so "exact" really means "exact within tolerances"; getting the tolerances and the arithmetic order right is what keeps that honest.).
//! * **Hard Netlib regression** — `25fv47` and `80bau3b` at their published
//!   optima, the large LPs that motivate the LU (the dense `B⁻¹` is ~290× off,
//!   `2026-06-28-lp-einheit-hard (the honest goal verdict on the `hard` Netlib tier: ~290× slower than HiGHS once the simplex does real work (dense `B⁻¹` + Dantzig), inverting the quick suite. Sizes the sparse-LU / Devex roadmap; seeds the hard-tier lp/regression-gate baseline.)`). These are slow in a debug
//!   build, so they are `#[ignore]` and run explicitly
//!   (`cargo nextest run -p einheit-lp --run-ignored all`) when validating the
//!   factorization.
//!
//! Every check is on the *objective value* and feasibility — never which vertex
//! or how many iterations (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)): the LU may legitimately change the
//! pivot path while the optimum, an instance property, must not move.

mod common;

use common::{OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent, fixture};
use einheit_lp::basis::{DenseInverse, SparseLu};
use einheit_lp::simplex::{Options, solve, solve_with_basis};
use einheit_lp::solution::Status;
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense};

const INF: f64 = f64::INFINITY;

/// Tiny deterministic LCG (mirrors `solve_invariants.rs` / `basis_solve_property.rs`).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + u * (hi - lo)
    }
}

/// Assemble an [`Lp`] from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes,
/// transposing into the crate's CSC form. (Each test binary keeps its own small
/// builder rather than sharing one, so the helper stays close to its use.)
fn build(
    sense: Sense,
    obj: &[f64],
    obj_offset: f64,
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
        name: "factorization".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset,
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

/// A transportation / assignment-style LP whose solve takes many pivots, forcing
/// the periodic refactorize/resync to fire repeatedly. Supply `s` sources and
/// `d` sinks with random costs; minimize cost subject to flow balance. The known
/// optimum is computed independently by re-solving — what matters is that across
/// the long pivot sequence (and the refactorizations within it) the answer is
/// *stable and feasible*, never drifting.
fn random_transportation(rng: &mut Rng, s: usize, d: usize) -> Lp {
    // Variables: flow x_{i,j}, i in 0..s, j in 0..d. Column index = i*d + j.
    let n = s * d;
    let obj: Vec<f64> = (0..n).map(|_| rng.uniform(1.0, 9.0)).collect();
    // Each source ships exactly 1 unit; each sink receives s/d units so the
    // problem is balanced and feasible. Rows: s supply equalities + d demand
    // equalities (one redundant, which exercises a degenerate/rank-deficient
    // augmented system — good stress for the factorization).
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    for i in 0..s {
        let mut coeffs = vec![0.0; n];
        for j in 0..d {
            coeffs[i * d + j] = 1.0;
        }
        rows.push((coeffs, 1.0, 1.0)); // supply i ships 1 unit
    }
    let per_sink = s as f64 / d as f64;
    for j in 0..d {
        let mut coeffs = vec![0.0; n];
        for i in 0..s {
            coeffs[i * d + j] = 1.0;
        }
        rows.push((coeffs, per_sink, per_sink)); // demand j
    }
    let col_bounds = vec![(0.0, 1.0); n];
    build(Sense::Minimize, &obj, 0.0, &col_bounds, &rows)
}

/// A long solve (many pivots → many periodic refactorizations) must return the
/// **same** optimum each run and a feasible point. We re-solve and compare the
/// objective value only; the pivot path and chosen vertex may differ
/// (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)), but a factorization that drifts would show up as a moved
/// objective or a violated constraint.
#[test]
fn long_solve_optimum_is_stable_across_refactorizations() {
    let mut rng = Rng(0x_DEAD_BEEF_0607_2026);
    for trial in 0..8u32 {
        let s = 6 + (trial as usize % 4); // 6..=9 sources
        let d = 3; // sinks chosen so s/d is integral when s%3==0; else fractional demand
        let lp = random_transportation(&mut rng, s, d);

        let sol = solve(&lp, &Options::default());
        assert_eq!(
            sol.status,
            Status::Optimal,
            "trial {trial}: balanced transportation LP is feasible and bounded"
        );
        assert_feasible_and_consistent(&lp, &sol);

        // The optimum is an instance property: a second solve must reproduce the
        // value even if the factorization took a different pivot path.
        let sol2 = solve(&lp, &Options::default());
        assert_eq!(sol2.status, Status::Optimal, "trial {trial}: re-solve");
        assert_close(
            sol2.objective,
            sol.objective,
            OPT_TOL,
            &format!("trial {trial}: optimum stable across re-solve (factorization churn)"),
        );
    }
}

/// Tightening `max_iters` to a tiny cap forces an `IterationLimit` instead of a
/// wrong `Optimal` on a problem that needs more pivots — a guard that a
/// factorization update never *fakes* convergence. With the default cap the same
/// instance solves to its true optimum; we assert both halves so the cap is the
/// only thing that changed.
#[test]
fn iteration_cap_yields_limit_not_a_false_optimum() {
    let mut rng = Rng(0x_CAFE_F00D_0607_2026);
    let lp = random_transportation(&mut rng, 9, 3);

    let full = solve(&lp, &Options::default());
    assert_eq!(full.status, Status::Optimal, "default cap solves it");
    assert_feasible_and_consistent(&lp, &full);

    let capped = solve(
        &lp,
        &Options {
            max_iters: 1,
            ..Options::default()
        },
    );
    // With a 1-iteration cap the solver must report IterationLimit, not claim a
    // bogus Optimal. (If the trivial start were already optimal this would be
    // Optimal — random costs make that astronomically unlikely, but we only
    // assert the status is *not a false optimum at the wrong value*.)
    if capped.status == Status::Optimal {
        assert_close(
            capped.objective,
            full.objective,
            OPT_TOL,
            "if capped solve reports Optimal it must be the true optimum, not a fake",
        );
    } else {
        assert_eq!(
            capped.status,
            Status::IterationLimit,
            "a hard iteration cap yields IterationLimit, never a wrong Optimal"
        );
    }
}

/// An LP whose constraint coefficients span many orders of magnitude — the
/// ill-conditioned regime where threshold pivoting in the LU matters
/// (LP numerics — how the einheit-lp stays accurate, the engine-specific application of general numerical-stability practice.). The optimum is worked out by hand so the test is a true
/// correctness check, not a self-consistency tautology.
///
/// `min x + y` s.t. `1e6·x + 1e-6·y ≥ 1e6` and `x ≤ 1`, `x,y ≥ 0`.
/// The first row forces `1e6·x + 1e-6·y ≥ 1e6`. With `x ≤ 1`, the cheapest way
/// to satisfy it is `x = 1` (contributing `1e6`), `y = 0`: objective `1`. Any
/// `x < 1` would need `y ≈ (1e6 − 1e6·x)/1e-6 = 1e12·(1 − x)`, hugely expensive.
/// So the optimum is `1` at `(1, 0)` — a value a digit-losing solve would miss.
#[test]
fn ill_conditioned_coefficients_reach_hand_computed_optimum() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        0.0,
        &[(0.0, 1.0), (0.0, INF)],
        &[(vec![1e6, 1e-6], 1e6, INF)],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(
        sol.objective,
        1.0,
        OPT_TOL,
        "ill-conditioned 1e6/1e-6 row: optimum is 1 at (x,y)=(1,0)",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

/// A second ill-conditioned case with the large coefficient on the *cheap*
/// variable, so the solver must pivot on a small entry to stay accurate.
/// `min 1000·x + y` s.t. `1e-7·x + y = 5`, `x ≤ 1`, `x,y ≥ 0`.
/// Minimizing, push `x` down: `x = 0` ⇒ `y = 5`, objective `5`. (`x = 1` gives
/// `y = 5 − 1e-7 ≈ 5`, objective `≈1005` — far worse.) Optimum `5` at `(0, 5)`.
#[test]
fn ill_conditioned_small_pivot_reaches_hand_computed_optimum() {
    let lp = build(
        Sense::Minimize,
        &[1000.0, 1.0],
        0.0,
        &[(0.0, 1.0), (0.0, INF)],
        &[(vec![1e-7, 1.0], 5.0, 5.0)],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(
        sol.objective,
        5.0,
        OPT_TOL,
        "ill-conditioned small-pivot row: optimum is 5 at (x,y)=(0,5)",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Hard Netlib regression (slow; #[ignore]) ------------------------------------------------
//
// The large LPs that motivate the sparse LU. Published optima (re-confirmed by
// HiGHS, `2026-06-28-lp-einheit-hard (the honest goal verdict on the `hard` Netlib tier: ~290× slower than HiGHS once the simplex does real work (dense `B⁻¹` + Dantzig), inverting the quick suite. Sizes the sparse-LU / Devex roadmap; seeds the hard-tier lp/regression-gate baseline.)`):
//   25fv47   = 5501.8458883
//   80bau3b  = 987224.19241
//   greenbea = -72555248.130   (the dense B⁻¹ baseline TIMED OUT on this one;
//                               the sparse LU is the first build to solve it)
// A wrong value here is a *correctness* failure of the factorization, not a slow
// result. Ignored by default because they are minutes-slow in a debug build with
// the dense baseline; run with `--run-ignored all` to validate the LU.

/// 25fv47 (Netlib, 822×1571) — published optimum 5501.8458883.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to validate the factorization"]
fn hard_25fv47_known_optimum() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47.mps must parse");
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "25fv47 is feasible and bounded"
    );
    assert_close(sol.objective, 5_501.845_888_3, OPT_TOL, "25fv47 optimum");
    assert_feasible_and_consistent(&lp, &sol);
}

/// 80bau3b (Netlib, 2263×9799) — published optimum 987224.19241.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to validate the factorization"]
fn hard_80bau3b_known_optimum() {
    let lp = parse_mps(&fixture("80bau3b.mps")).expect("80bau3b.mps must parse");
    let sol = solve(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "80bau3b is feasible and bounded"
    );
    assert_close(sol.objective, 987_224.192_41, OPT_TOL, "80bau3b optimum");
    assert_feasible_and_consistent(&lp, &sol);
}

/// greenbea (Netlib, 2393×5405) — published optimum −72555248.130. The dense
/// `B⁻¹` baseline **timed out** on this instance (`> 120 s`,
/// `2026-06-28-lp-einheit-hard (the honest goal verdict on the `hard` Netlib tier: ~290× slower than HiGHS once the simplex does real work (dense `B⁻¹` + Dantzig), inverting the quick suite. Sizes the sparse-LU / Devex roadmap; seeds the hard-tier lp/regression-gate baseline.)`); the sparse LU is the first
/// build to solve it, so this is greenbea's *first* correctness gate. The optimum
/// is ≈ −7.26e7 and published to three decimals, so an absolute 1e-6 band is the
/// wrong tool — we assert a **relative** tolerance (the solve matches to ~1e-12
/// relative). Slowest of the tier (~60 s release); `#[ignore]`, run with
/// `--run-ignored all`.
///
/// greenbea is also the **eta-budget cliff canary**: it is the instance that
/// falsely reported `Unbounded` once the eta chain was allowed to drift too long
/// (`2026-06-28-lp-einheit-refactorize (post-LU + post-Devex profile: the wall moved to **`refactorize` (~58–84 %)**. An `eta_budget` sweep shows a large speedup (10×/3×/2.3×) but a **hard correctness cliff** on ill-conditioned bases (`greenbea` falsely reports `Unbounded` above budget ~100) — motivating a residual-triggered refactorize instead of a fixed count.)`). The explicit
/// not-`Unbounded` assertion below makes a refactorize-policy regression read as
/// exactly that — a false-`Unbounded` cliff, not a vague "wrong objective"
/// (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".): status correctness).
#[test]
#[ignore = "slow large Netlib LP (~60s release); run with --run-ignored all to validate the factorization"]
fn hard_greenbea_known_optimum() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    let sol = solve(&lp, &Options::default());
    // Sharp anti-cliff assertion first: greenbea is bounded, so a `Unbounded`
    // here is the eta-budget conditioning cliff (ratio test misfiring on a
    // drifted eta chain), the exact failure a residual-triggered refactorize
    // must prevent.
    assert_ne!(
        sol.status,
        Status::Unbounded,
        "greenbea is a BOUNDED LP (optimum −72555248.130) — a `Unbounded` here is the \
         eta-budget conditioning cliff: the refactorize policy let the eta chain drift \
         until the ratio test misfired (2026-06-28-lp-einheit-refactorize (post-LU + post-Devex profile: the wall moved to **`refactorize` (~58–84 %)**. An `eta_budget` sweep shows a large speedup (10×/3×/2.3×) but a **hard correctness cliff** on ill-conditioned bases (`greenbea` falsely reports `Unbounded` above budget ~100) — motivating a residual-triggered refactorize instead of a fixed count.))"
    );
    assert_eq!(
        sol.status,
        Status::Optimal,
        "greenbea is feasible and bounded"
    );
    assert_close_rel(sol.objective, -72_555_248.130, 1e-6, "greenbea optimum");
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Adversarial guards for the two load-bearing sparse-LU fixes ------------------------------
//
// The sparse LU's correctness on large LPs rests on two coupled choices (math,
// milestone 3): a *fixed* (not ∝ m) eta-update budget, and a largest-pivot
// tiebreak among tied min-ratio rows in the ratio test. These tests exercise the
// mechanisms directly so a future regression of either is caught here, small and
// fast, rather than only as a hard-instance crash.

/// **Eta-drift guard (cross-implementation).** The sparse LU bounds its eta chain
/// and refactorizes periodically; the dense inverse resyncs on the driver's own
/// cadence. If the bounded-eta + refactorize path ever drifts, the two
/// factorizations stop agreeing on a long solve. Solving the *same* hard instance
/// with [`SparseLu`] and with [`DenseInverse`] via [`solve_with_basis`] and requiring
/// the **same optimum** is the behavioral guard — neither is allowed to be the
/// wrong one. `#[ignore]` (slow): run with `--run-ignored all`.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to validate eta-drift control"]
fn hard_25fv47_sparse_lu_agrees_with_dense_inverse() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47.mps must parse");

    let m = lp.num_rows();
    let sparse = solve_with_basis(&lp, &Options::default(), SparseLu::new(m));
    let dense = solve_with_basis(&lp, &Options::default(), DenseInverse::neg_identity(m));

    assert_eq!(sparse.status, Status::Optimal, "25fv47 via sparse LU");
    assert_eq!(dense.status, Status::Optimal, "25fv47 via dense inverse");
    // Both must hit the published optimum, and therefore each other.
    assert_close(
        sparse.objective,
        5_501.845_888_3,
        OPT_TOL,
        "sparse LU 25fv47",
    );
    assert_close(
        dense.objective,
        5_501.845_888_3,
        OPT_TOL,
        "dense inverse 25fv47",
    );
    assert_close(
        sparse.objective,
        dense.objective,
        OPT_TOL,
        "sparse LU vs dense inverse must agree on the optimum (no eta drift)",
    );
    assert_feasible_and_consistent(&lp, &sparse);
}

/// **Ratio-test largest-pivot tiebreak.** A degenerate LP where several basic
/// variables reach a bound at the *same* minimum ratio, but the pivot magnitudes
/// differ by orders of magnitude. Pivoting on the tiny entry would leave the basis
/// ill-conditioned and risk an inaccurate or stalled solve; the stable choice is
/// the largest-magnitude pivot among the ties. We assert the hand-computed
/// optimum, so picking the unstable pivot (or stalling) is caught as a wrong
/// objective, not just a slow one.
///
/// `max x₁ + x₂ + x₃`  s.t.
///   `x₁ + x₂ + x₃ ≤ 1`            (binds all three together)
///   `1e-8·x₁ + x₂   ≤ 1`          (slack large at the optimum; tiny coeff on x₁)
///   `0 ≤ xⱼ ≤ 1`
/// The first row caps the sum at 1, so the optimum objective is **1** (e.g. at
/// `x₁ = 1, x₂ = x₃ = 0`, or anywhere on the face `x₁+x₂+x₃ = 1` with the second
/// row slack). The `1e-8` coefficient creates a near-tie with a tiny pivot that a
/// naive ratio test could choose; the value `1` must come out regardless.
#[test]
fn degenerate_ratio_test_picks_a_stable_pivot() {
    let lp = build(
        Sense::Maximize,
        &[1.0, 1.0, 1.0],
        0.0,
        &[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        &[
            (vec![1.0, 1.0, 1.0], -INF, 1.0),
            (vec![1e-8, 1.0, 0.0], -INF, 1.0),
        ],
    );
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(
        sol.objective,
        1.0,
        OPT_TOL,
        "degenerate near-tie ratio test: optimum is 1 (sum capped by row 1)",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

/// A second degeneracy stress: many variables, a single binding knapsack-style
/// row, and a forest of equal-coefficient rows so multiple leaving candidates tie
/// at each pivot. Exercises the anti-cycling path (Bland fallback) and the
/// tiebreak together; the optimum is hand-known (push the whole budget onto the
/// cheapest objective coefficient).
///
/// `min Σ cⱼ xⱼ`  s.t.  `Σ xⱼ = 4`,  `xⱼ = xⱼ` mirrored by unit rows `xⱼ ≤ 1`,
/// `0 ≤ xⱼ ≤ 1`, with `c = [4, 1, 1, 1, 1, 9]`. To minimize, fill the four
/// cheapest unit-cost columns (the four `1`s) to 1 each: objective `4`.
#[test]
fn degenerate_equal_coefficient_rows_reach_known_optimum() {
    let n = 6;
    let c = vec![4.0, 1.0, 1.0, 1.0, 1.0, 9.0];
    // One equality budget row Σ xⱼ = 4, then a unit upper-bound row per variable
    // (redundant with the column bounds — deliberately, to manufacture ties).
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    rows.push((vec![1.0; n], 4.0, 4.0));
    for j in 0..n {
        let mut r = vec![0.0; n];
        r[j] = 1.0;
        rows.push((r, -INF, 1.0));
    }
    let lp = build(Sense::Minimize, &c, 0.0, &vec![(0.0, 1.0); n], &rows);
    let sol = solve(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(
        sol.objective,
        4.0,
        OPT_TOL,
        "fill the four unit-cost columns: optimum 4",
    );
    assert_feasible_and_consistent(&lp, &sol);
}

// --- Eta-budget sweep: the optimum is invariant to the refactorize cadence -------------
//
// The residual-triggered refactorize self-tunes the eta-chain length, with
// the count budget only a worst-case backstop. The correctness contract: the
// reported optimum must be **invariant to the budget** — a tiny budget (refactorize
// almost every pivot) and a large one must reach the same answer. The
// `SparseLu::with_eta_budget(m, k)` testing seam lets us vary `k` directly and
// assert that, pinning the eta-drift fix across the whole cadence rather than only
// at the default (2026-06-28-lp-einheit-refactorize (post-LU + post-Devex profile: the wall moved to **`refactorize` (~58–84 %)**. An `eta_budget` sweep shows a large speedup (10×/3×/2.3×) but a **hard correctness cliff** on ill-conditioned bases (`greenbea` falsely reports `Unbounded` above budget ~100) — motivating a residual-triggered refactorize instead of a fixed count.)).

/// Fast budget sweep on a mid-size LP that takes many pivots: solving with eta
/// budgets from 1 (refactorize constantly) to 1000 (rarely) must give the **same**
/// optimum. With the residual trigger as the real control, none of these may drift.
#[test]
fn eta_budget_does_not_change_the_optimum() {
    let mut rng = Rng(0x_5EED_B0DE_0608_2026);
    let lp = random_transportation(&mut rng, 9, 3);
    let m = lp.num_rows();

    // Reference optimum at the default factorization.
    let reference = solve(&lp, &Options::default());
    assert_eq!(reference.status, Status::Optimal, "reference solve");

    for &k in &[1usize, 2, 5, 50, 200, 1000] {
        let sol = solve_with_basis(&lp, &Options::default(), SparseLu::with_eta_budget(m, k));
        assert_eq!(
            sol.status,
            Status::Optimal,
            "budget {k}: a bounded transportation LP must stay Optimal across the cadence"
        );
        assert_close(
            sol.objective,
            reference.objective,
            OPT_TOL,
            &format!("budget {k}: optimum must be invariant to the eta-budget backstop"),
        );
        assert_feasible_and_consistent(&lp, &sol);
    }
}

/// The decisive gate: solve greenbea — the eta-budget **cliff canary** — at
/// large backstops that *previously* drove a false `Unbounded` (the sweep in
/// `2026-06-28-lp-einheit-refactorize (post-LU + post-Devex profile: the wall moved to **`refactorize` (~58–84 %)**. An `eta_budget` sweep shows a large speedup (10×/3×/2.3×) but a **hard correctness cliff** on ill-conditioned bases (`greenbea` falsely reports `Unbounded` above budget ~100) — motivating a residual-triggered refactorize instead of a fixed count.)` broke greenbea above
/// budget ~100). With the residual-triggered refactorize as the primary control,
/// even a large count backstop must stay correct: the residual trigger refactors
/// the ill-conditioned basis early enough that the chain never drifts into the
/// cliff. A failure here = regressed and the cliff is back. `#[ignore]` (slow,
/// solves greenbea several times); `--run-ignored all`.
///
/// The final budget (`100_000`) is far above any chain greenbea actually builds,
/// so it **effectively disables the count-cap backstop** — isolating the residual
/// trigger as the *sole* drift control. That it stays correct here proves the
/// residual trigger is load-bearing, not that some safe count cap is masking the
/// cliff (without the trigger, an unbounded count cap → the wrong answer).
///
/// **Raising the budget stopped being enough.** ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)
/// made the fill-based synthetic clock the default: it rebuilds when the eta file's nnz exceeds
/// `α × base_fill`, which on greenbea fires roughly every 370 pivots **regardless of the count
/// budget**. Budgets 500 and 100_000 therefore produce identical rebuild counts (13 each), the
/// residual trigger is never reached, and its counter reads 0 — so the non-vacuity assertion below
/// was failing on a premise the solver had outgrown, not on a regression.
///
/// Isolating the residual trigger now requires **disarming the clock**, which is exactly what
/// `refactor_clock_off()` is for. Measured 2026-08-20 on greenbea at budget 100_000:
/// clock ON → `residual_refactorizes = 0`; clock OFF → **7**, still Optimal. The trigger is alive;
/// it was being preempted by the clock.
///
/// Budget 150 also validates the **x_B long-chain resync**: at that budget
/// the eta chain runs up to 150 pivots before a forced rebuild; pivots 100–149 each
/// trigger a per-pivot `x_B` resync (the `XB_RESYNC_ETA_LEN = 100` guard). Without
/// that resync, a different pivot order (e.g. the cap8 Markowitz order) drives
/// path/`x_B` drift into a bad vertex from which the solve declares a false
/// `Infeasible`/`Unbounded`. The gate asserts `xb_resyncs >= 1` at budget 150 to
/// prove the guard actually fires (not just that the answer happens to be correct).
#[test]
#[ignore = "slow: solves greenbea at several eta budgets; run with --run-ignored all to gate/"]
fn greenbea_stays_optimal_across_eta_budgets_past_the_old_cliff() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    let m = lp.num_rows();

    // Budgets that span the old cliff: 50 (safe before), 150/500 (which falsely
    // reported Unbounded before the residual trigger), and 100_000 (count cap
    // effectively off — the residual trigger alone must hold). All must stay Optimal.
    for &k in &[50usize, 150, 500, 100_000] {
        let sol = solve_with_basis(&lp, &Options::default(), SparseLu::with_eta_budget(m, k));
        assert_ne!(
            sol.status,
            Status::Unbounded,
            "greenbea at eta budget {k}: false `Unbounded` means the residual-triggered \
             refactorize failed to catch the eta drift — the conditioning cliff is back"
        );
        assert_eq!(
            sol.status,
            Status::Optimal,
            "greenbea at eta budget {k} must solve to Optimal"
        );
        assert_close_rel(
            sol.objective,
            -72_555_248.130,
            1e-6,
            &format!("greenbea optimum at eta budget {k}"),
        );
        assert_feasible_and_consistent(&lp, &sol);

        // At the huge budget the count-cap backstop is effectively off, so the
        // residual-triggered refactorize is the *sole* drift control — and on
        // greenbea (the ill-conditioned cliff instance) it MUST actually fire.
        // Asserting it did converts "the answer happens to be correct" into "the
        // drift trigger demonstrably did the work": if a regression silenced the
        // trigger, this count drops to 0 here even when the answer is still right
        // by luck. Only checked at the huge budget — at small budgets
        // the eta-count cap pre-empts the residual trigger, so a 0 there is fine.
        if k == 100_000 {
            // The shipped configuration above proves greenbea stays correct past the old cliff.
            // It cannot prove WHY, because ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)'s fill clock rebuilds long before the count
            // budget is approached. Re-solve with the clock disarmed so the residual trigger really
            // is the sole drift control — the condition this gate's docstring claims — and only
            // then assert it fired.
            let isolated = solve_with_basis(
                &lp,
                &Options::default(),
                SparseLu::with_eta_budget(m, k).refactor_clock_off(),
            );
            assert_eq!(
                isolated.status,
                Status::Optimal,
                "greenbea at eta budget {k} with the fill clock disarmed must still be Optimal — \
                 the residual trigger alone has to hold the cliff"
            );
            assert_close_rel(
                isolated.objective,
                -72_555_248.130,
                1e-6,
                &format!("greenbea optimum at eta budget {k}, fill clock disarmed"),
            );
            // Non-vacuity, now on a setup that can actually produce the condition. Measured 7 on
            // 2026-08-20; asserted `>= 1` rather than as a margin floor because this count is
            // drift-path dependent and one sample does not establish its variance — the measured
            // value is recorded here instead so erosion is visible by comparison
            // (2026-08-20-a-guard-at-zero-reports-extinction-not-erosion (A non-vacuity guard written as `counter > 0` stays green while its coverage collapses by 97%. It reports extinction, never erosion. Assert a margin floor against the measured value instead.)).
            assert!(
                isolated.residual_refactorizes >= 1,
                "greenbea at eta budget {k} with the fill clock disarmed: the residual-triggered \
                 refactorize never fired (residual_refactorizes = 0) — with both the count cap and \
                 the fill clock out of the way it is the only drift control, so a 0 means the \
                 trigger is silent and the gate is hollow. Measured 7 on 2026-08-20."
            );
        }

        // At budget 150 the eta chain runs [0, 150) pivots before a forced rebuild;
        // each pivot past XB_RESYNC_ETA_LEN=100 triggers the per-pivot x_B resync
        // (guard). That guard is what keeps an alternative pivot order (e.g. the
        // cap8 Markowitz order) from drifting into a false Infeasible/Unbounded.
        // Asserting xb_resyncs >= 1 here proves the guard fires (non-hollow gate) —
        // without it, removing XB_RESYNC_ETA_LEN would still pass this test by luck
        // on the exact Markowitz order, while silently breaking the cap8 variant.
        if k == 150 {
            assert!(
                sol.xb_resyncs >= 1,
                "greenbea at eta budget {k}: the x_B long-chain resync never fired \
                 (xb_resyncs = 0) — at budget 150 the eta chain must reach \
                 XB_RESYNC_ETA_LEN=100 and trigger per-pivot resyncs; a 0 means the \
                 guard is silent and the gate is hollow "
            );
        }

        // The total counter is the single choke-point count, so it must equal the sum of
        // every per-TRIGGER category plus the one startup factorization at every budget — a drift in
        // this invariant means a refactorize path stopped going through `refactorize_basis`.
        // The triggers PARTITION the total: each `refactorize_basis` call has exactly one primary
        // trigger — startup, residual-drift, eta-budget, or `other` (the uncategorized robustness
        // rebuilds: dual-loop cycle-break, no-entering / no-leaving drift-retry reinverts, the
        // post-handoff primal-cleanup pre-factor, the primal no-progress retry, and the
        // bound-flip→cost-shift fallback reset). So:
        //   refactorizes == 1 (startup) + residual + eta_budget + other.
        // `singular_repairs` is deliberately NOT in this sum: a basis repair is an
        // *overlay* on whichever trigger fired (it happens INSIDE `refactorize_basis`, after the
        // caller already bumped its trigger counter), not a fifth trigger — counting it here would
        // double-count any refactorize that both fired a trigger and needed a repair (it did, on
        // greenbea at budget 100000: an `other` cycle-break that also repaired). It is asserted
        // separately below as a bounded overlay. Before the identity summed `singular_repairs`
        // *instead* of `other` and passed only by luck — the singular repairs happened to land on the
        // (then-uncounted) `other` refactorizes, so it proxied their count until a budget-50
        // cycle-break that did NOT repair broke it (124 vs 125). With the `other` trigger bucket the
        // partition is exact and the identity holds at every budget.
        assert_eq!(
            sol.refactorizes,
            1 + sol.residual_refactorizes + sol.eta_budget_refactorizes + sol.other_refactorizes,
            "greenbea at eta budget {k}: total refactorizes ({}) must equal startup(1) + \
             residual({}) + eta_budget({}) + other({}) [singular_repairs({}) is an overlay, not a \
             trigger]",
            sol.refactorizes,
            sol.residual_refactorizes,
            sol.eta_budget_refactorizes,
            sol.other_refactorizes,
            sol.singular_repairs,
        );
        // `singular_repairs` is a bounded overlay on the trigger partition: every repair happens on
        // a refactorize that some trigger already counted, so it can never exceed the total.
        assert!(
            sol.singular_repairs <= sol.refactorizes,
            "greenbea at eta budget {k}: singular_repairs ({}) overlays the refactorize triggers, so \
             it cannot exceed the total ({})",
            sol.singular_repairs,
            sol.refactorizes,
        );

        // Inverse of the residual story: a SMALL eta budget forces frequent from-scratch rebuilds
        // via the eta-budget path (the count cap is the active drift control there), so the
        // eta-budget counter MUST fire many times — this is exactly the refactorize *frequency*
        // Forrest–Tomlin sets out to cut, so the FT before/after proof reads off this number.
        if k == 50 {
            assert!(
                sol.eta_budget_refactorizes >= 10,
                "greenbea at eta budget {k}: eta-budget refactorizes = {} — a tight budget must \
                 force frequent rebuilds; near-zero means the eta-budget trigger isn't counted",
                sol.eta_budget_refactorizes
            );
        }
    }
}
