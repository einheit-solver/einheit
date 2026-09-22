//! The MIR core (Cutting planes — valid inequalities added to tighten the LP relaxation: constraints that cut off the current fractional solution without excluding any integer feasible point.): the mixed-integer-rounding function applied to a
//! single **bound-complemented** row, plus the bound substitution that produces that row from an
//! original constraint and maps the resulting cut back to original space.
//!
//! One engine, two row sources (the v1 design from the scoping): this module is the shared
//! core; the original-row separator feeds it here (single-row c-MIR, no aggregation), and the GMI
//! separator will feed it optimal-tableau rows once the LP-side tableau surface exists.
//!
//! ## Numerical honesty: exact derivation, outward rounding
//!
//! A floating-point Gomory/MIR derivation is the classic way a solver silently cuts off the true
//! optimum — the very first exact-oracle battery caught a `1/(1−f0)` coefficient whose f64
//! rounding made the cut rationally invalid at a tight feasible point. So this module derives the
//! cut **exactly**: every f64 in the model is a dyadic rational, the whole derivation runs in
//! `BigRational` (root-only work — never on the per-node hot path), and the final cut is rounded
//! **outward** into f64 (the numerically-safe-cuts construction, Cook–Dash–Fukasawa–Goycoolea):
//! coefficients round to nearest — with *directed* rounding where a variable's box is open on the
//! unsafe side — and the RHS absorbs the exact worst-case rounding error over the box, rounded
//! up. The shipped f64 cut is therefore **provably valid**, and `tests/cut_validity.rs` checks
//! exactly that claim in exact arithmetic. Everything else is **rejection-over-cleanup**: a row
//! that trips a guard produces no cut — we never repair a doubtful coefficient, because a
//! repaired cut is a cut whose validity argument we no longer have.
//!
//! ## The MIR inequality
//!
//! For a base inequality in complemented space — every variable nonnegative,
//!
//! ```text
//!   Σ_{j∈I} a_j·y_j + Σ_{j∈C} g_j·w_j ≤ b        y_j ∈ Z≥0,  w_j ≥ 0
//! ```
//!
//! with `f0 = b − ⌊b⌋ ∈ (0, 1)` and `f_j = a_j − ⌊a_j⌋`, the MIR cut is
//!
//! ```text
//!   Σ_{j∈I} ( ⌊a_j⌋ + max(f_j − f0, 0)/(1 − f0) )·y_j  +  (1/(1−f0))·Σ_{j∈C, g_j<0} g_j·w_j
//!     ≤ ⌊b⌋
//! ```
//!
//! (positive continuous coefficients are relaxed to 0 — dropping them only weakens the LHS of a
//! `≤` row, so validity is preserved). GMI is this same function applied to an optimally-basic
//! tableau row.

use einheit_lp::Lp;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

/// Generation-side rejection thresholds (scoping §3). All carry-defaulted; tunable when the
/// benchmark pulls a knob, never silently.
#[derive(Debug, Clone, Copy)]
pub struct MirParams {
    /// `f0` must sit in `[f0_tau, 1 − f0_tau]` — an RHS too close to integral yields a cut that
    /// is numerically indistinguishable from the Chvátal round-down and explodes `1/(1−f0)`.
    pub f0_tau: f64,
    /// Reject a derived cut whose `max|coef| / min-nonzero|coef|` exceeds this dynamism cap.
    pub max_dynamism: f64,
    /// Reject a derived cut carrying any nonzero coefficient with magnitude below this — we do
    /// NOT drop tiny coefficients (that is the cleanup path other solvers take; we refuse).
    pub min_coef: f64,
    /// Reject a derived cut whose RHS magnitude exceeds this.
    pub max_rhs: f64,
}

impl Default for MirParams {
    fn default() -> Self {
        Self {
            f0_tau: 0.01,
            max_dynamism: 1e6,
            min_coef: 1e-9,
            max_rhs: 1e8,
        }
    }
}

/// A cut in **original variable space**: `Σ coefs[k]·x[cols[k]] ≤ rhs`. Sparse, columns strictly
/// increasing. Validity is *provable*, not asymptotic — the derivation is exact and the f64
/// rounding is outward (see the module docs); `tests/cut_validity.rs` is the arm that checks it.
#[derive(Debug, Clone, PartialEq)]
pub struct Cut {
    pub cols: Vec<usize>,
    pub coefs: Vec<f64>,
    pub rhs: f64,
}

impl Cut {
    /// LHS activity at a point (original space).
    #[must_use]
    pub fn activity(&self, x: &[f64]) -> f64 {
        self.cols
            .iter()
            .zip(&self.coefs)
            .map(|(&j, &c)| c * x[j])
            .sum()
    }

    /// Violation at a point: `activity − rhs` (positive ⇔ the point is cut off).
    #[must_use]
    pub fn violation(&self, x: &[f64]) -> f64 {
        self.activity(x) - self.rhs
    }

    /// `violation / ‖coefs‖₂` — the efficacy the manager ranks by (a violation measured in
    /// units of the cut's own scale, so cuts of different magnitudes compare fairly).
    #[must_use]
    pub fn efficacy(&self, x: &[f64]) -> f64 {
        let norm = self.coefs.iter().map(|c| c * c).sum::<f64>().sqrt();
        if norm > 0.0 {
            self.violation(x) / norm
        } else {
            0.0
        }
    }
}

/// Exact dyadic rational of a finite f64.
fn rat(f: f64) -> BigRational {
    BigRational::from_float(f).expect("finite f64 model datum")
}

/// How one original variable was complemented into the nonnegative row space.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Complement {
    /// `y_j = x_j − l_j` (shift at the finite lower bound `l_j`).
    AtLower(f64),
    /// `y_j = u_j − x_j` (complement at the finite upper bound `u_j`).
    AtUpper(f64),
}

/// One term of the complemented base row (exact).
#[derive(Debug, Clone)]
struct Term {
    col: usize,
    /// Coefficient of the nonnegative variable in the complemented row — exact.
    coef: BigRational,
    complement: Complement,
    /// Whether integrality may be EXPLOITED for this term. An integer variable whose chosen
    /// bound is non-integral is treated as continuous — exploiting less integrality than exists
    /// is always a valid relaxation; claiming more never is.
    integral: bool,
}

/// A single base inequality `Σ terms ≤ rhs` in complemented (all-nonnegative) space, held
/// exactly, remembering how to map a derived cut back to original variables.
#[derive(Debug, Clone)]
pub struct BaseRow {
    terms: Vec<Term>,
    rhs: BigRational,
}

impl BaseRow {
    /// Build the complemented base row for one `≤` inequality `Σ coefs[k]·x[cols[k]] ≤ rhs` of
    /// the original model, complementing each variable to the finite bound **nearer `x*`** (the
    /// standard bound-substitution heuristic — it keeps the complemented point small, which is
    /// where the MIR function bites). Returns `None` when a participating variable has no finite
    /// bound on the side we need (v1 rejects such rows — no big-M synthesis).
    #[must_use]
    pub fn from_le_row(
        lp: &Lp,
        cols: &[usize],
        coefs: &[f64],
        rhs: f64,
        x_star: &[f64],
    ) -> Option<Self> {
        debug_assert_eq!(cols.len(), coefs.len());
        let mut terms = Vec::with_capacity(cols.len());
        let mut b = rat(rhs);
        for (&j, &a) in cols.iter().zip(coefs) {
            if a == 0.0 {
                continue;
            }
            let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
            let complement = match (lo.is_finite(), hi.is_finite()) {
                (false, false) => return None, // free variable — v1 rejects the row
                (true, false) => Complement::AtLower(lo),
                (false, true) => Complement::AtUpper(hi),
                (true, true) => {
                    // both finite: pick the bound nearer the separation point
                    if x_star[j] - lo <= hi - x_star[j] {
                        Complement::AtLower(lo)
                    } else {
                        Complement::AtUpper(hi)
                    }
                }
            };
            let a_r = rat(a);
            let (coef, bound) = match complement {
                Complement::AtLower(l) => {
                    b -= &a_r * rat(l);
                    (a_r, l)
                }
                Complement::AtUpper(u) => {
                    b -= &a_r * rat(u);
                    (-a_r, u)
                }
            };
            // integrality survives complementation only across an integral bound
            let integral = lp.col_type[j].is_integer() && bound.fract() == 0.0;
            terms.push(Term {
                col: j,
                coef,
                complement,
                integral,
            });
        }
        Some(Self { terms, rhs: b })
    }

    /// Apply the MIR function exactly and map the cut back to original space with **outward
    /// rounding** (module docs). `None` = a rejection rule fired (no cut, by design) or the row
    /// yields nothing (`f0` out of band).
    #[must_use]
    pub fn mir_cut(&self, lp: &Lp, params: &MirParams) -> Option<Cut> {
        let f0 = &self.rhs - self.rhs.floor();
        if f0 < rat(params.f0_tau) || f0 > rat(1.0 - params.f0_tau) {
            return None;
        }
        let one_minus_f0 = BigRational::from_integer(1.into()) - &f0;

        // MIR coefficients in complemented space — exact.
        let mut c_terms: Vec<(usize, BigRational, Complement)> =
            Vec::with_capacity(self.terms.len());
        for t in &self.terms {
            let c = if t.integral {
                let fl = t.coef.floor();
                let f_j = &t.coef - &fl;
                if f_j > f0 {
                    fl + (f_j - &f0) / &one_minus_f0
                } else {
                    fl
                }
            } else if t.coef.is_negative() {
                &t.coef / &one_minus_f0
            } else {
                BigRational::zero() // positive continuous part relaxed away
            };
            if !c.is_zero() {
                c_terms.push((t.col, c, t.complement));
            }
        }
        if c_terms.is_empty() {
            return None;
        }

        // Un-complement into original space — exact: y = x − l ⇒ +c·x, rhs += c·l;
        // y = u − x ⇒ −c·x, rhs −= c·u.
        let mut rhs_exact = self.rhs.floor();
        let mut exact: Vec<(usize, BigRational)> = Vec::with_capacity(c_terms.len());
        for (col, c, complement) in c_terms {
            match complement {
                Complement::AtLower(l) => {
                    rhs_exact += &c * rat(l);
                    exact.push((col, c));
                }
                Complement::AtUpper(u) => {
                    rhs_exact -= &c * rat(u);
                    exact.push((col, -c));
                }
            }
        }
        exact.sort_unstable_by_key(|(col, _)| *col);

        // Outward rounding into f64: nearest where both box sides are finite (the RHS margin
        // covers either sign of error), DIRECTED toward the safe side where the box is open —
        // an unbounded coordinate admits no finite margin, so the error must have the sign the
        // open side tolerates (u=+∞ needs c_f64 ≤ c_exact; l=−∞ needs c_f64 ≥ c_exact).
        let mut cols = Vec::with_capacity(exact.len());
        let mut coefs = Vec::with_capacity(exact.len());
        let mut margin = BigRational::zero(); // max over the box of Σ (c_f64 − c_exact)·x_j
        for (col, c_exact) in &exact {
            let (lo, hi) = (lp.col_lower[*col], lp.col_upper[*col]);
            let mut c_f64 = c_exact.to_f64()?;
            // `to_f64` is best-effort, not guaranteed correctly rounded — so directed rounding
            // VERIFIES rationally and steps ulps until the error sign is safe, refusing (never
            // trusting) if a few steps don't get there. A box open on one side has a finite
            // bound on the other by construction (`from_le_row` rejects free variables).
            if !hi.is_finite() {
                let mut steps = 0;
                while rat(c_f64) > *c_exact {
                    c_f64 = c_f64.next_down();
                    steps += 1;
                    if steps > 4 {
                        return None;
                    }
                }
            } else if !lo.is_finite() {
                let mut steps = 0;
                while rat(c_f64) < *c_exact {
                    c_f64 = c_f64.next_up();
                    steps += 1;
                    if steps > 4 {
                        return None;
                    }
                }
            }
            // Worst-case contribution of this coordinate's rounding error over the box:
            // max of err·x over [lo, hi] is err·hi for err > 0, err·lo for err < 0.
            let err = rat(c_f64) - c_exact;
            if err.is_positive() {
                if !hi.is_finite() {
                    return None;
                }
                margin += &err * rat(hi);
            } else if err.is_negative() {
                if !lo.is_finite() {
                    return None;
                }
                margin += &err * rat(lo);
            }
            if c_f64 != 0.0 {
                cols.push(*col);
                coefs.push(c_f64);
            } else if !c_exact.is_zero() {
                return None; // a nonzero exact coefficient rounded to zero: refuse, don't drop
            }
        }
        // RHS: exact + margin, rounded UP to the next f64 so the inequality only ever weakens.
        let rhs_safe = rhs_exact + margin;
        let mut rhs = rhs_safe.to_f64()?;
        let mut steps = 0;
        while rat(rhs) < rhs_safe {
            rhs = rhs.next_up();
            steps += 1;
            if steps > 8 {
                return None;
            }
        }

        // Rejection rules — refuse, never repair.
        let mut max_a = 0.0f64;
        let mut min_a = f64::INFINITY;
        for &c in &coefs {
            let a = c.abs();
            if a < params.min_coef {
                return None; // near-zero coefficient: no silent dropping
            }
            max_a = max_a.max(a);
            min_a = min_a.min(a);
        }
        if max_a == 0.0 || max_a / min_a > params.max_dynamism || rhs.abs() > params.max_rhs {
            return None;
        }
        Some(Cut { cols, coefs, rhs })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{LpBuilder, VarType};

    /// A small LP whose first `n_int` columns are integer, boxed as given (the builder is
    /// continuous-only, — tests stamp `col_type` after `build`, like the driver fixtures).
    fn boxed_lp(bounds: &[(f64, f64)], n_int: usize) -> Lp {
        let mut b = LpBuilder::new();
        for (i, &(lo, hi)) in bounds.iter().enumerate() {
            b.add_var(format!("v{i}"), 0.0, lo, hi);
        }
        let mut lp = b.build().unwrap();
        for j in 0..n_int {
            lp.col_type[j] = VarType::Integer;
        }
        lp
    }

    /// `y − s ≤ 2.5`, `y ∈ Z ∩ [0, 10]`, `s ∈ [0, 10]` — the textbook MIR row:
    /// `f0 = 0.5` ⇒ cut `y − 2s ≤ 2` (integer coef ⌊1⌋ + max(0−.5,0)/.5 = 1; continuous −1/.5).
    /// Every quantity is dyadic, so the exact pipeline reproduces it with zero margin.
    #[test]
    fn textbook_mir_row() {
        let lp = boxed_lp(&[(0.0, 10.0), (0.0, 10.0)], 1);
        let x_star = vec![2.5, 0.0];
        let base =
            BaseRow::from_le_row(&lp, &[0, 1], &[1.0, -1.0], 2.5, &x_star).expect("bounded row");
        let cut = base
            .mir_cut(&lp, &MirParams::default())
            .expect("f0 = 0.5 in band");
        assert_eq!(cut.cols, vec![0, 1]);
        assert_eq!(cut.coefs, vec![1.0, -2.0]);
        assert_eq!(cut.rhs, 2.0);
        // and it separates the fractional point
        assert!(cut.violation(&x_star) > 0.4);
    }

    /// A pure-integer row degrades to the Chvátal–Gomory round-down when every `f_j ≤ f0`.
    #[test]
    fn pure_integer_round_down() {
        let lp = boxed_lp(&[(0.0, 5.0), (0.0, 5.0)], 2);
        // 1.2·x0 + 1.4·x1 ≤ 3.5: f0 = 0.5, f_j = {0.2, 0.4} both ≤ f0 ⇒ ⌊·⌋ coefficients.
        let base = BaseRow::from_le_row(&lp, &[0, 1], &[1.2, 1.4], 3.5, &[0.0, 0.0]).unwrap();
        let cut = base.mir_cut(&lp, &MirParams::default()).unwrap();
        assert_eq!(cut.coefs, vec![1.0, 1.0]);
        assert_eq!(cut.rhs, 3.0);
    }

    /// `f0` outside the tau band ⇒ no cut (the rejection is the feature).
    #[test]
    fn near_integral_rhs_rejected() {
        let lp = boxed_lp(&[(0.0, 5.0)], 1);
        let base = BaseRow::from_le_row(&lp, &[0], &[1.0], 3.0001, &[0.0]).unwrap();
        assert!(base.mir_cut(&lp, &MirParams::default()).is_none());
    }

    /// A row touching a free variable is rejected whole — no big-M synthesis.
    #[test]
    fn free_variable_rejects_row() {
        let lp = boxed_lp(&[(0.0, 5.0), (f64::NEG_INFINITY, f64::INFINITY)], 1);
        assert!(BaseRow::from_le_row(&lp, &[0, 1], &[1.0, 1.0], 2.5, &[0.0, 0.0]).is_none());
    }

    /// Upper-bound complementation round-trips back to original space with a valid cut.
    #[test]
    fn upper_complement_roundtrip() {
        let lp = boxed_lp(&[(0.0, 4.0)], 1);
        // −1.5·y ≤ −3.2 (i.e. y ≥ 2.133…): x* near the upper bound picks AtUpper.
        let base = BaseRow::from_le_row(&lp, &[0], &[-1.5], -3.2, &[3.9]).unwrap();
        let cut = base.mir_cut(&lp, &MirParams::default()).expect("in band");
        // Validity spot-check across the whole (tiny) lattice of the base-feasible region.
        for yv in 0..=4 {
            let x = [f64::from(yv)];
            if -1.5 * x[0] <= -3.2 {
                assert!(
                    cut.violation(&x) <= 0.0,
                    "cut removes integer point y={yv}: {cut:?}"
                );
            }
        }
    }

    /// The exact pipeline's signature move: a `1/3` coefficient (non-dyadic) rounds into f64 and
    /// the RHS margin absorbs the rounding — the cut stays provably valid at a TIGHT point.
    #[test]
    fn nondyadic_coefficient_gets_a_safe_rhs() {
        let lp = boxed_lp(&[(0.0, 3.0), (0.0, 3.0)], 1);
        // 1.5·x0 + 1·x1 ≤ 2.5 with f0 = 0.5 makes the integer coefficient ⌊1.5⌋ + (0.5−0.5)/0.5
        // … dyadic; instead force a 1/3: RHS fraction f0 = 0.25, integer f_j = 0.5 ⇒
        // 0 + (0.5−0.25)/0.75 = 1/3 — non-dyadic.
        let base = BaseRow::from_le_row(&lp, &[0, 1], &[0.5, -1.0], 0.25, &[0.5, 0.0]).unwrap();
        let cut = base.mir_cut(&lp, &MirParams::default()).expect("in band");
        // The 1/3-family coefficient is not exactly representable; the margin may bump the RHS by
        // ulps. Whatever the numbers, validity is the contract, exhaustively at integer x0:
        for x0 in 0..=3 {
            for x1v in [0.0, 0.75, 1.5, 2.25, 3.0] {
                let p = [f64::from(x0), x1v];
                if 0.5 * p[0] - p[1] <= 0.25 {
                    // ≤ 1e-12: the CUT is rationally valid (the gate test proves that exactly);
                    // this f64 dot product may round by ~1 ulp — eval error, not cut error.
                    assert!(cut.violation(&p) <= 1e-12, "invalid at {p:?}: {cut:?}");
                }
            }
        }
    }
}
