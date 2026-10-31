//! Property-style: **scaling preserves the optimum across random ILL-CONDITIONED LPs.**
//!
//! Geometric-mean scaling is a strictly-positive diagonal transform
//! `A[i][j] → row[i]·A[i][j]·col[j]`, so for a *feasible, bounded* LP the scaled solve must reach the
//! **same optimal objective** (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)) and return a point **feasible in the original
//! coordinates** (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.)) as the unscaled solve — regardless of which optimal vertex either
//! run lands on (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). This is the *fuzzed* counterpart to the campaign gate, which
//! checks same-optimum only on the fixed Sprint set: a small seeded generator produces many boxed
//! LPs with a **wide coefficient-magnitude spread** (so the scaler actually engages — the regime the
//! default-on flip/turned on), and every instance is cross-checked scaled-vs-unscaled.
//!
//! Non-vacuity is asserted directly: the ungated scaler must fire on a solid majority of the
//! generated instances (otherwise "scaled" would silently be the unscaled solve). Both the shipped
//! **gated default** (`GeometricMean::default`) and the always-firing **ungated** scaler are checked;
//! the gated default legitimately *declines* on a matrix whose imbalance is not row×column separable
//! (then it solves unscaled — still the same optimum). Correctness only, never the pivot path.
//! Scaling — multiplies each row and column of the constraint matrix by a positive factor before solving, to improve numerical conditioning., Numerical stability — MIP solving is done in floating point, so "exact" really means "exact within tolerances"; getting the tolerances and the arithmetic order right is what keeps that honest..

use crate::common;

use common::{OPT_TOL, assert_close_rel, assert_feasible_and_consistent};
use einheit::lp::scaling::{GeometricMean, Scaler};
use einheit::lp::simplex::{Options, solve, solve_with_scaler};
use einheit::lp::solution::Status;
use einheit::model::{Lp, Sense};

/// Tiny deterministic LCG — reproducible instance generation, no extern crate (mirrors
/// `solve_invariants.rs` so the two property suites share one generator idiom).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    /// Uniform float in `[lo, hi]`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + u * (hi - lo)
    }
    /// Small integer in `[0, n)`.
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    /// A nonzero coefficient with a random power-of-ten magnitude in `10^[-2, 2]` and a random sign:
    /// magnitude in `[0.5, 2]·10^e` — bounded away from zero (no near-singular coefficient) yet
    /// spanning ~4 orders across a matrix, which is what makes the geometric-mean scaler engage.
    fn ill_conditioned_coeff(&mut self) -> f64 {
        let e = self.below(5) as i32 - 2; // exponent in {-2,-1,0,1,2}
        let sign = if self.below(2) == 0 { 1.0 } else { -1.0 };
        sign * self.uniform(0.5, 2.0) * 10f64.powi(e)
    }
}

/// A random boxed LP (`0 ≤ x_j ≤ ub_j`) with `m` two-sided rows whose windows straddle the activity
/// at the box midpoint — so that midpoint is feasible for every row and the LP is feasible; boxed
/// columns make it bounded, so the correct status is always `Optimal`. Coefficients carry a wide
/// magnitude spread (`ill_conditioned_coeff`) and each row window is sized proportional to its
/// activity, keeping the feasible region non-degenerate at every magnitude.
fn random_illconditioned_boxed_lp(rng: &mut Rng, n: usize, m: usize) -> Lp {
    let sense = if rng.below(2) == 0 {
        Sense::Minimize
    } else {
        Sense::Maximize
    };
    let obj: Vec<f64> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
    let col_lower = vec![0.0; n];
    let col_upper: Vec<f64> = (0..n).map(|_| rng.uniform(1.0, 5.0)).collect();

    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    let mut row_lower = vec![f64::NEG_INFINITY; m];
    let mut row_upper = vec![f64::INFINITY; m];

    let mut dense = vec![vec![0.0f64; n]; m];
    for (i, row) in dense.iter_mut().enumerate() {
        let mut activity_mid = 0.0;
        for (j, slot) in row.iter_mut().enumerate() {
            // keep ~half the entries (sparse-ish), each with a wide-magnitude coefficient
            if rng.below(2) == 0 {
                let a = rng.ill_conditioned_coeff();
                *slot = a;
                activity_mid += a * (col_upper[j] * 0.5);
            }
        }
        // Window straddles the midpoint activity with slack proportional to its magnitude, so the
        // box midpoint is feasible for this row at any coefficient scale (never a razor-thin slab).
        let slack = activity_mid.abs() * rng.uniform(0.2, 0.6) + rng.uniform(1.0, 3.0);
        row_lower[i] = activity_mid - slack;
        row_upper[i] = activity_mid + slack;
    }
    for j in 0..n {
        for (i, row) in dense.iter().enumerate() {
            if row[j] != 0.0 {
                row_idx.push(i);
                val.push(row[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }

    Lp {
        name: "scaling-same-optimum".into(),
        sense,
        obj,
        obj_offset: rng.uniform(-2.0, 2.0),
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

#[test]
fn scaling_preserves_optimum_on_random_illconditioned_lps() {
    let mut rng = Rng(0x5ca1_ab1e_0682_0818);
    const TRIALS: u32 = 200;
    let mut fired = 0u32;

    for trial in 0..TRIALS {
        let n = 1 + (rng.below(5) as usize); // 1..=5 variables
        let m = rng.below(5) as usize; // 0..=4 rows
        let lp = random_illconditioned_boxed_lp(&mut rng, n, m);
        let opts = Options::default();

        // The reference: the unscaled solve of this boxed (bounded) feasible LP.
        let unscaled = solve(&lp, &opts);
        assert_eq!(
            unscaled.status,
            Status::Optimal,
            "trial {trial}: a boxed feasible LP must solve to Optimal, got {:?}",
            unscaled.status
        );
        assert_feasible_and_consistent(&lp, &unscaled);

        // Non-vacuity bookkeeping: did the ungated scaler engage on this matrix?
        if !GeometricMean::ungated().compute(&lp).is_identity() {
            fired += 1;
        }

        // The ungated scaler ALWAYS fires when there is spread — the strongest exercise of the
        // scale → solve → unscale path. It must reach the same optimum and a feasible point.
        let ungated = solve_with_scaler(&lp, &opts, &GeometricMean::ungated());
        assert_eq!(
            ungated.status,
            Status::Optimal,
            "trial {trial}: ungated-scaled solve status"
        );
        assert_close_rel(
            ungated.objective,
            unscaled.objective,
            OPT_TOL,
            &format!("trial {trial}: ungated-scaled optimum must equal the unscaled optimum"),
        );
        assert_feasible_and_consistent(&lp, &ungated);

        // The shipped gated default (default-on carry): fires where scaling well-conditions the
        // matrix, declines (solves unscaled) otherwise — either way the optimum is preserved.
        let gated = solve_with_scaler(&lp, &opts, &GeometricMean::default());
        assert_eq!(
            gated.status,
            Status::Optimal,
            "trial {trial}: gated-default-scaled solve status"
        );
        assert_close_rel(
            gated.objective,
            unscaled.objective,
            OPT_TOL,
            &format!("trial {trial}: gated-default optimum must equal the unscaled optimum"),
        );
        assert_feasible_and_consistent(&lp, &gated);
    }

    // Non-vacuity: the generator is built to be ill-conditioned, so the scaler must have engaged on a
    // solid majority — otherwise the "scaled" arms silently degrade to the unscaled solve.
    assert!(
        fired >= TRIALS / 2,
        "the ungated scaler engaged on only {fired}/{TRIALS} instances — the property is running \
         mostly vacuously; widen the generated coefficient spread"
    );
}
