//! Matrix **scaling** — multiply each row and column of `A` by a positive factor before the LP is
//! factorized, to shrink the spread of coefficient magnitudes. A well-scaled matrix factorizes with
//! a lower condition number, so the [`simplex`](crate::lp::simplex) solves are more accurate and the
//! feasibility tolerance means what it says. The solution is **unscaled on return**, so scaling
//! changes *how* the answer is computed, never *what* it is (concept page: `concepts/lp-solver/scaling`).
//!
//! This is the deeper half of the / `brazil3` false-`Infeasible` fix: the [relative feasibility
//! tolerance][crate::lp::simplex] handles the certification bar, but an extremely ill-conditioned basis
//! (e.g. `brazil3` unscaled) needs the conditioning *itself* improved, which only scaling does.
//!
//! The scaler is a swappable strategy behind the [`Scaler`] trait (ADR 0002 (Pluggable strategies)): the default is
//! [`GeometricMean`], the simplex standard. Factors are rounded to **powers of two** (an exact
//! exponent shift — zero round-off), and an **improvement gate** skips scaling entirely on a matrix
//! that is already well-balanced.
//!
//! ## The transform (and why the objective is invariant)
//!
//! With row factors `r` and column factors `s`, the scaled problem replaces `A[i][j]` by
//! `r_i · A[i][j] · s_j` and substitutes `x'_j = x_j / s_j`. Then:
//! - row activity `(A'x')_i = r_i (Ax)_i`, so row bounds scale by `r_i`;
//! - variable bounds `col_lo ≤ x_j ≤ col_hi` become `col_lo/s_j ≤ x'_j ≤ col_hi/s_j`;
//! - objective `cost_j` becomes `cost_j · s_j`, so `cost'·x' = Σ (cost_j s_j)(x_j/s_j) = cost·x`
//!   **exactly** — the reported objective needs no unscaling, only `x_j = s_j · x'_j` does.

use crate::model::Model;

/// A no-scaling band: if every nonzero coefficient already lies in `[1/RANGE, RANGE]`, scaling is
/// skipped (it would waste work and can only add round-off). Mirrors HiGHS's `[0.2, 5.0]` band.
const NO_SCALE_RANGE: f64 = 5.0;

/// Fixed pass count for the iterated geometric-mean sweep (alternating rows then columns). HiGHS
/// uses 6 fixed passes with no inter-pass convergence test; geometric-mean converges fast.
const GEOMETRIC_MEAN_PASSES: usize = 6;

/// **residual-conditioning gate.** Keep a computed scaling only if it lands the scaled coefficient
/// spread `max|a|/min|a|` at or below this bar. Scaling changes the pivot path (never bit-identical
/// when it fires) while keeping the optimum; it pays off only when it actually delivers a
/// well-conditioned matrix. Models where scaling helps or is neutral land well below the bar;
/// models where it only perturbs the path for a still-ill-conditioned matrix land an order of
/// magnitude above it. It is a *conditioning* bar, not a curated instance list — it generalizes to
/// any future matrix by whether diagonal scaling can well-condition it.
// **residual-conditioning gate.** Keep a computed scaling only if it lands the scaled
// coefficient spread `max|a|/min|a|` at or below this bar. Scaling is a same-optimum pivot-path
// change (never bit-identical when it fires); it pays off only when it actually delivers a
// well-conditioned matrix. Measured on the Sprint cross-section (presolve on *and* off, identical
// residuals): the instances where scaling wins or is neutral land the residual **≤ 23.4**
// (csched007 15.75 → ~4× wall win; the node-LP members 4.0–23.4 → neutral, same optimum), while
// the instances where scaling only perturbs the path for a still-ill-conditioned residual land
// **≥ 268.75** (25fv47 268.75, scfxm2 499, greenbea ~1e3 — the measured wall *losers/flats*). The
// bar sits in that 17× gap with ~2.7×/4.2× margin either side, so the gate fires exactly on the
// scaling-beneficial class and leaves the rest byte-identical to the unscaled carry. It is a
// *conditioning* bar, not a curated instance list — it generalizes to any future matrix by whether
// diagonal scaling can well-condition it.
const WELL_CONDITIONED_RESIDUAL_BAR: f64 = 64.0;

/// Row and column scale factors for a [`Model`]: `A[i][j] → row[i] · A[i][j] · col[j]`. All strictly
/// positive; an identity scaling (no-op) has every entry `1.0`.
#[derive(Debug, Clone)]
pub struct Scaling {
    /// Per-row factors `r`, length `m`.
    pub row: Vec<f64>,
    /// Per-column factors `s`, length `n`.
    pub col: Vec<f64>,
}

impl Scaling {
    /// The identity scaling for an `m × n` problem — every factor `1.0`, so [`apply`](Self::apply)
    /// returns an unchanged clone and [`unscale_x`](Self::unscale_x) is a no-op.
    #[must_use]
    pub fn identity(m: usize, n: usize) -> Self {
        Self {
            row: vec![1.0; m],
            col: vec![1.0; n],
        }
    }

    /// Whether this scaling is the identity (no row/column factor differs from 1).
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.row.iter().all(|&r| r == 1.0) && self.col.iter().all(|&c| c == 1.0)
    }

    /// Produce the **scaled** copy of `lp`: `A[i][j] → row[i]·A[i][j]·col[j]`, row bounds `·row[i]`,
    /// column bounds `/col[j]`, objective `·col[j]`. The original is left untouched (scaling is a
    /// pure function of the model); solve the returned `Model`, then [`unscale_x`](Self::unscale_x) its
    /// primal solution.
    #[must_use]
    pub fn apply(&self, lp: &Model) -> Model {
        let mut out = lp.clone();
        let n = lp.num_cols();
        // A[i][j] · row[i] · col[j]: walk CSC, scale each nonzero by its column factor and its row
        // factor (the row is `row_idx[k]`).
        for j in 0..n {
            let cj = self.col[j];
            for k in out.col_ptr[j]..out.col_ptr[j + 1] {
                out.val[k] = lp.val[k] * self.row[lp.row_idx[k]] * cj;
            }
            // Objective scales by the column factor.
            out.obj[j] = lp.obj[j] * cj;
            // Variable bounds divide by the column factor (`x'_j = x_j / col[j]`). Infinities are
            // preserved (`finite / positive` stays finite; `inf / positive = inf`).
            out.col_lower[j] = lp.col_lower[j] / cj;
            out.col_upper[j] = lp.col_upper[j] / cj;
        }
        // Row bounds multiply by the row factor.
        for i in 0..lp.num_rows() {
            out.row_lower[i] = lp.row_lower[i] * self.row[i];
            out.row_upper[i] = lp.row_upper[i] * self.row[i];
        }
        out
    }

    /// Map a primal solution of the **scaled** problem back to the original variables in place:
    /// `x_j = col[j] · x'_j`. The objective value is already in original units (see module docs), so
    /// only `x` needs this.
    pub fn unscale_x(&self, x: &mut [f64]) {
        for (xj, &cj) in x.iter_mut().zip(&self.col) {
            *xj *= cj;
        }
    }

    /// Map row duals of the scaled model back: `A' = R·A·C`, `c' = C·c`, so `A'ᵀy' = c'` gives
    /// `Aᵀ(R·y') = c` and the original duals are `y = R·y'`.
    pub fn unscale_y(&self, y: &mut [f64]) {
        for (yi, &ri) in y.iter_mut().zip(&self.row) {
            *yi *= ri;
        }
    }
}

/// A swappable matrix-scaling strategy (ADR 0002 (Pluggable strategies)). Computes [`Scaling`] factors from the LP's
/// coefficient pattern; the driver [`apply`](Scaling::apply)s them before factorizing and
/// [`unscale_x`](Scaling::unscale_x)es the result on return.
pub trait Scaler {
    /// Compute scale factors for `lp`. May return [`Scaling::identity`] to decline scaling (e.g. an
    /// already-well-balanced matrix); the driver treats an identity scaling as a no-op fast path.
    fn compute(&self, lp: &Model) -> Scaling;
}

/// **Iterated geometric-mean scaling** — the simplex default. Each pass scales every row (then every
/// column) by the reciprocal geometric mean `1/√(max·min)` of its current nonzero magnitudes,
/// alternating for a fixed number of passes (`GEOMETRIC_MEAN_PASSES`, currently 6); factors are
/// rounded to powers of two and the whole scaling is discarded if the matrix is already well-balanced
/// (the no-scale band) **or if scaling cannot bring the residual spread below
/// [`residual_bar`](Self::residual_bar)** (the conditioning gate).
#[derive(Debug, Clone, Copy)]
pub struct GeometricMean {
    /// The residual-conditioning gate: keep the scaling only when it lands the scaled
    /// coefficient spread at or below this bar (see `WELL_CONDITIONED_RESIDUAL_BAR`). Set to
    /// [`f64::INFINITY`] via [`GeometricMean::ungated`] to keep any strict narrowing (the raw
    /// substrate — retained for research reproducibility, e.g. re-deriving the greenbea storm).
    pub residual_bar: f64,
}

impl Default for GeometricMean {
    /// The armed scaler: the residual-conditioning gate at `WELL_CONDITIONED_RESIDUAL_BAR`.
    fn default() -> Self {
        Self {
            residual_bar: WELL_CONDITIONED_RESIDUAL_BAR,
        }
    }
}

impl GeometricMean {
    /// The armed default (residual-gated) scaler — equivalent to [`GeometricMean::default`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The **ungated** geometric-mean scaler: keep any strict spread narrowing, with no residual
    /// gate (`residual_bar = ∞`). This is the raw substrate; it fires on every non-balanced
    /// matrix (including the ones the gate declines as still-ill-conditioned). Kept for research
    /// reproducibility and A/B characterization — the shipped `lp.simplex.scaling.enabled` path uses the gated default.
    #[must_use]
    pub fn ungated() -> Self {
        Self {
            residual_bar: f64::INFINITY,
        }
    }
}

/// Round `f` to the nearest power of two: `2^round(log2 f)`. Multiplying by an exact power of two
/// only shifts the floating-point exponent, so the scaling introduces **zero** round-off. `f` is
/// strictly positive here (it is a reciprocal geometric mean of positive magnitudes).
fn round_pow2(f: f64) -> f64 {
    if f == 0.0 || !f.is_finite() {
        return 1.0;
    }
    (f.log2().round()).exp2()
}

impl Scaler for GeometricMean {
    fn compute(&self, lp: &Model) -> Scaling {
        let m = lp.num_rows();
        let n = lp.num_cols();
        let mut scaling = Scaling::identity(m, n);
        if lp.nnz() == 0 {
            return scaling;
        }

        // No-scale band: if every coefficient is already within `[1/RANGE, RANGE]`, skip — scaling
        // a balanced matrix only wastes work and can add round-off.
        let (mut amin, mut amax) = (f64::INFINITY, 0.0_f64);
        for &v in &lp.val {
            let a = v.abs();
            if a > 0.0 {
                amin = amin.min(a);
                amax = amax.max(a);
            }
        }
        if amax <= NO_SCALE_RANGE && amin >= 1.0 / NO_SCALE_RANGE {
            return scaling; // already well-balanced
        }

        // Iterated geometric-mean: alternately rebalance rows then columns. Work on the *scaled*
        // magnitude `|A[i][j]| · row[i] · col[j]` each pass, recomputing per-row / per-column
        // min·max with the factors so far. The CSC layout gives columns directly; rows are gathered
        // via `row_idx`.
        for _ in 0..GEOMETRIC_MEAN_PASSES {
            // --- rows ---
            let mut rmin = vec![f64::INFINITY; m];
            let mut rmax = vec![0.0_f64; m];
            for j in 0..n {
                let cj = scaling.col[j];
                for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                    let i = lp.row_idx[k];
                    let a = (lp.val[k] * scaling.row[i] * cj).abs();
                    if a > 0.0 {
                        rmin[i] = rmin[i].min(a);
                        rmax[i] = rmax[i].max(a);
                    }
                }
            }
            for i in 0..m {
                if rmax[i] > 0.0 {
                    let g = (rmax[i] * rmin[i]).sqrt();
                    if g > 0.0 && g.is_finite() {
                        scaling.row[i] *= round_pow2(1.0 / g);
                    }
                }
            }
            // --- columns ---
            let mut cmin = vec![f64::INFINITY; n];
            let mut cmax = vec![0.0_f64; n];
            for j in 0..n {
                let cj = scaling.col[j];
                for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                    let i = lp.row_idx[k];
                    let a = (lp.val[k] * scaling.row[i] * cj).abs();
                    if a > 0.0 {
                        cmin[j] = cmin[j].min(a);
                        cmax[j] = cmax[j].max(a);
                    }
                }
            }
            for j in 0..n {
                if cmax[j] > 0.0 {
                    let g = (cmax[j] * cmin[j]).sqrt();
                    if g > 0.0 && g.is_finite() {
                        scaling.col[j] *= round_pow2(1.0 / g);
                    }
                }
            }
        }

        // Improvement gate: keep the scaling only if it actually narrowed the coefficient spread.
        // Otherwise discard (return identity) and solve unscaled.
        let before = amax / amin;
        let (mut smin, mut smax) = (f64::INFINITY, 0.0_f64);
        for j in 0..n {
            let cj = scaling.col[j];
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let a = (lp.val[k] * scaling.row[lp.row_idx[k]] * cj).abs();
                if a > 0.0 {
                    smin = smin.min(a);
                    smax = smax.max(a);
                }
            }
        }
        let after = smax / smin;
        // residual-conditioning gate: keep the scaling only if it BOTH strictly narrows the
        // spread AND lands the residual at or below `self.residual_bar` — i.e. scaling ships only
        // when it actually delivers a well-conditioned matrix. A matrix whose imbalance is not
        // cleanly row×column separable (e.g. greenbea, whose 10⁷ spread scales down to a still-loose
        // ~1e3 residual) narrows a lot yet stays ill-conditioned; scaling it only perturbs the pivot
        // path for a residual that is still bad, a measured net wall loss. Declining it keeps that
        // solve byte-identical to the unscaled carry, while csched007 (residual 15.75 ≤ bar) keeps
        // its ~4× win. Written as a positive test so the NaN/equal cases fall through to identity
        // without a negated partial-order compare.
        if after < before && after <= self.residual_bar {
            scaling
        } else {
            Scaling::identity(m, n)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Sense, VarType};

    /// A 2×2 LP with one tiny and one huge coefficient, built directly in CSC, for the apply/unscale
    /// algebra checks. `min x0 + x1` s.t. `[[1e6, 1], [1, 1e-3]] x ∈ [lo, hi]`, box `[0, 10]`.
    fn unbalanced_lp() -> Model {
        Model {
            name: "scaling-test".into(),
            sense: Sense::Minimize,
            obj: vec![1.0, 1.0],
            obj_offset: 0.0,
            // column-major: col0 = [(0,1e6),(1,1)], col1 = [(0,1),(1,1e-3)]
            col_ptr: vec![0, 2, 4],
            row_idx: vec![0, 1, 0, 1],
            val: vec![1e6, 1.0, 1.0, 1e-3],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![10.0, 10.0],
            row_lower: vec![0.0, 0.0],
            row_upper: vec![100.0, 100.0],
            col_type: vec![VarType::Continuous; 2],
            col_names: vec!["x0".into(), "x1".into()],
            row_names: vec!["c0".into(), "c1".into()],
        }
    }

    #[test]
    fn round_pow2_is_an_exact_exponent_shift() {
        assert_eq!(round_pow2(1.0), 1.0);
        assert_eq!(round_pow2(2.0), 2.0);
        assert_eq!(round_pow2(3.0), 4.0); // 3 rounds to 2^2 = 4 (log2 3 ≈ 1.58 → 2)
        assert_eq!(round_pow2(0.3), 0.25); // 2^-2
        assert_eq!(round_pow2(1e6).log2().fract(), 0.0); // a power of two
        assert_eq!(round_pow2(0.0), 1.0); // degenerate guards
        assert_eq!(round_pow2(f64::INFINITY), 1.0);
    }

    #[test]
    fn identity_scaling_is_a_noop() {
        let lp = unbalanced_lp();
        let id = Scaling::identity(lp.num_rows(), lp.num_cols());
        assert!(id.is_identity());
        let out = id.apply(&lp);
        assert_eq!(out.val, lp.val);
        assert_eq!(out.obj, lp.obj);
        assert_eq!(out.col_lower, lp.col_lower);
        assert_eq!(out.row_upper, lp.row_upper);
        let mut x = vec![3.0, 7.0];
        id.unscale_x(&mut x);
        assert_eq!(x, vec![3.0, 7.0]);
    }

    #[test]
    fn apply_transforms_matrix_bounds_and_objective_consistently() {
        let lp = unbalanced_lp();
        let scaling = Scaling {
            row: vec![2.0, 0.5],
            col: vec![4.0, 8.0],
        };
        let out = scaling.apply(&lp);
        // A[i][j] * row[i] * col[j]:
        // (0,0)=1e6*2*4, (1,0)=1*0.5*4, (0,1)=1*2*8, (1,1)=1e-3*0.5*8
        assert_eq!(out.val, vec![1e6 * 8.0, 4.0 * 0.5, 16.0, 1e-3 * 4.0]);
        // objective *= col
        assert_eq!(out.obj, vec![4.0, 8.0]);
        // col bounds /= col
        assert_eq!(out.col_upper, vec![10.0 / 4.0, 10.0 / 8.0]);
        // row bounds *= row
        assert_eq!(out.row_upper, vec![100.0 * 2.0, 100.0 * 0.5]);
    }

    #[test]
    fn unscale_inverts_the_column_substitution() {
        // x'_j = x_j / col[j], so unscale (× col[j]) recovers x_j.
        let scaling = Scaling {
            row: vec![1.0],
            col: vec![4.0, 0.25],
        };
        let mut x_scaled = vec![2.0, 40.0]; // = original [8, 10] / [4, 0.25]
        scaling.unscale_x(&mut x_scaled);
        assert_eq!(x_scaled, vec![8.0, 10.0]);
    }

    #[test]
    fn geometric_mean_narrows_a_badly_scaled_matrix() {
        let lp = unbalanced_lp(); // coefficient spread 1e6 / 1e-3 = 1e9
        // Ungated: isolate the narrowing MATH from the residual gate (this 2×2 is cleanly
        // row×column separable, so it also passes the gated default — but the assertion here is
        // about the scaling itself, not the gate).
        let scaling = GeometricMean::ungated().compute(&lp);
        assert!(!scaling.is_identity(), "a 1e9-spread matrix must be scaled");
        // Every factor is a power of two (exact, no round-off).
        for &f in scaling.row.iter().chain(&scaling.col) {
            assert_eq!(f.log2().fract(), 0.0, "factor {f} is not a power of two");
        }
        // The scaled coefficient spread is strictly narrower than the original.
        let scaled = scaling.apply(&lp);
        let mags: Vec<f64> = scaled.val.iter().map(|v| v.abs()).collect();
        let spread = mags.iter().cloned().fold(0.0, f64::max)
            / mags.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(
            spread < 1e9,
            "scaled spread {spread:e} must beat the original 1e9"
        );
    }

    #[test]
    fn no_scale_band_leaves_a_balanced_matrix_alone() {
        let mut lp = unbalanced_lp();
        // Replace with a well-balanced matrix (all coefficients in [0.5, 2]).
        lp.val = vec![1.0, 2.0, 0.5, 1.0];
        let scaling = GeometricMean::default().compute(&lp);
        assert!(
            scaling.is_identity(),
            "an already-balanced matrix must not be scaled (no-scale band)"
        );
    }

    // **residual-conditioning gate.** The gate keeps a computed scaling only when it lands the
    // residual coefficient spread at or below the bar — so a bar *below* the residual the factors
    // actually achieve declines (identity → the solve stays byte-identical to the unscaled carry),
    // and a bar *above* it keeps the scaling. Self-calibrating: it measures the achieved residual
    // from the same factors the gate compares against, then checks the decision on both sides of it
    // (no fragile hard-coded expected value). This is the greenbea-vs-csched007 split in miniature —
    // scaling that cannot bring the residual under the bar is not worth the pivot-path perturbation,
    // while scaling that can is kept.
    #[test]
    fn residual_gate_keeps_or_declines_by_the_bar() {
        let lp = unbalanced_lp(); // a strongly separable 1e9-spread 2×2 — the factors DO narrow it
        // The ungated scaler keeps any strict narrowing, so it fires and gives us the factors.
        let factors = GeometricMean::ungated().compute(&lp);
        assert!(
            !factors.is_identity(),
            "the ungated scaler keeps a strict narrowing"
        );
        // Measure the residual spread those factors achieve — exactly the `after` the gate compares.
        let scaled = factors.apply(&lp);
        let mags: Vec<f64> = scaled
            .val
            .iter()
            .map(|v| v.abs())
            .filter(|&a| a > 0.0)
            .collect();
        let resid = mags.iter().copied().fold(0.0_f64, f64::max)
            / mags.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            resid > 1.0,
            "the test matrix must have a nontrivial residual"
        );
        // A bar below the achieved residual declines; a bar above keeps it.
        let below = GeometricMean {
            residual_bar: resid * 0.5,
        };
        let above = GeometricMean {
            residual_bar: resid * 2.0,
        };
        assert!(
            below.compute(&lp).is_identity(),
            "a bar below the achieved residual ({resid:e}) must decline (identity)"
        );
        assert!(
            !above.compute(&lp).is_identity(),
            "a bar above the achieved residual must keep the scaling"
        );
    }
}
