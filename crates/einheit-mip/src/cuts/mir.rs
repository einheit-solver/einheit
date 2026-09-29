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
//! repaired cut is a cut whose validity argument we no longer have. The one change to a
//! coefficient we do make keeps its argument: a coefficient below `min_coef` is **relaxed
//! through its variable's bound in exact arithmetic** (`Σ rest + c·x ≤ r` with `x ∈ [l, u]`
//! implies `Σ rest ≤ r − min(c·x)`), and refused when that bound is infinite.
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
//!
//! ## c-MIR: the divisor
//!
//! A row with integer data and an integral right-hand side has `f0 = 0` and yields nothing as it
//! stands. The c-MIR heuristic of Marchand & Wolsey (2001) divides the complemented row by a
//! positive `δ` first — any positive multiple of a valid inequality is valid — trying `δ = 1`,
//! each distinct `|a_j|` of an integer term strictly inside its bounds at the separation point,
//! and three halvings of the best, and keeps the most efficacious result. The search runs in
//! `f64` ([`screen_cmir`]) and only picks `δ`; the cut itself is derived exactly for that `δ`
//! ([`BaseRow::mir_cut_scaled`]).

use super::RowView;
use einheit_lp::Lp;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::BTreeMap;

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

/// A finite `f64` as the exact pair `(m, e)` with value `m·2^e`.
fn parts(f: f64) -> (i64, i64) {
    let bits = f.to_bits();
    let sign = if bits >> 63 == 0 { 1 } else { -1 };
    let exp = ((bits >> 52) & 0x7ff) as i64;
    let frac = (bits & 0x000f_ffff_ffff_ffff) as i64;
    if exp == 0 {
        (sign * frac, -1074) // subnormal (or zero)
    } else {
        (sign * (frac | 1 << 52), exp - 1075)
    }
}

/// An exact dyadic rational `m·2^e`. Every `f64` is one, and so is every sum and product of
/// them, so a sum of `f64` products accumulates exactly as shifted integers — no gcd per
/// operation, which is what makes a rational sum over thousands of nonzeros slow. Converted to a
/// [`BigRational`] once per coefficient.
#[derive(Debug, Clone)]
struct Dyadic {
    m: BigInt,
    e: i64,
}

impl Dyadic {
    fn zero() -> Self {
        Dyadic {
            m: BigInt::zero(),
            e: 0,
        }
    }

    /// `self += m·2^e`.
    fn add_raw(&mut self, m: BigInt, e: i64) {
        if m.is_zero() {
            return;
        }
        if self.m.is_zero() {
            (self.m, self.e) = (m, e);
        } else if e >= self.e {
            self.m += m << ((e - self.e) as usize);
        } else {
            let acc = std::mem::take(&mut self.m) << ((self.e - e) as usize);
            (self.m, self.e) = (acc + m, e);
        }
    }

    /// `self += a·b` for finite `a`, `b`, exactly (a 53-bit by 53-bit product fits an `i128`).
    fn add_product(&mut self, a: f64, b: f64) {
        let ((ma, ea), (mb, eb)) = (parts(a), parts(b));
        self.add_raw(BigInt::from(i128::from(ma) * i128::from(mb)), ea + eb);
    }

    /// `self += c·f` for a dyadic `c` and a finite `f`, exactly.
    fn add_scaled(&mut self, c: &Dyadic, f: f64) {
        let (mf, ef) = parts(f);
        if mf != 0 {
            self.add_raw(&c.m * mf, c.e + ef);
        }
    }

    /// `r` as a dyadic, when its (reduced) denominator is a power of two.
    fn from_rational(r: &BigRational) -> Option<Self> {
        let (m, d) = r.clone().into_raw();
        let k = d.trailing_zeros()?;
        if d.bits() != k + 1 {
            return None;
        }
        Some(Dyadic {
            m,
            e: -i64::try_from(k).ok()?,
        })
    }

    fn to_rational(&self) -> BigRational {
        if self.e >= 0 {
            BigRational::from_integer(self.m.clone() << (self.e as usize))
        } else {
            BigRational::new(self.m.clone(), BigInt::one() << ((-self.e) as usize))
        }
    }
}

/// How one original variable was complemented into the nonnegative row space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Complement {
    /// `y_j = x_j − l_j` (shift at the finite lower bound `l_j`).
    AtLower(f64),
    /// `y_j = u_j − x_j` (complement at the finite upper bound `u_j`).
    AtUpper(f64),
}

/// The bound a variable in `[lo, hi]` is complemented at, given its value `x` at the separation
/// point: the finite bound **nearer `x`** (the standard bound-substitution heuristic — it keeps
/// the complemented point small, which is where the MIR function bites). `None` for a free
/// variable (v1 rejects such rows — no big-M synthesis). The f64 screen and the exact
/// derivation both call this, so they always complement identically.
pub(super) fn choose_complement(lo: f64, hi: f64, x: f64) -> Option<Complement> {
    match (lo.is_finite(), hi.is_finite()) {
        (false, false) => None,
        (true, false) => Some(Complement::AtLower(lo)),
        (false, true) => Some(Complement::AtUpper(hi)),
        (true, true) => Some(if x - lo <= hi - x {
            Complement::AtLower(lo)
        } else {
            Complement::AtUpper(hi)
        }),
    }
}

/// Divisors tried per base row: at most this many distinct `|a_j|` values (plus `δ = 1` and the
/// three halvings of the best). Provisional — not fitted; it bounds the screen's work per row.
const MAX_DIVISORS: usize = 8;

/// Halvings of the best divisor tried after the `|a_j|` sweep (`δ/2, δ/4, δ/8`), as in the
/// c-MIR heuristic of Marchand & Wolsey (2001).
const DIVISOR_HALVINGS: u32 = 3;

/// A complemented base-row term in plain `f64` — the screen's view (see [`screen_cmir`]).
#[derive(Debug, Clone, Copy)]
pub(super) struct ScreenTerm {
    /// Coefficient of the nonnegative variable in the complemented row.
    pub(super) a: f64,
    /// The complemented variable's value at the separation point.
    pub(super) y: f64,
    /// The complemented variable's upper bound (`u − l`, possibly `+∞`).
    pub(super) y_ub: f64,
    pub(super) integral: bool,
}

/// Efficacy of the MIR cut of `Σ a·y ≤ b`, scaled by `1/delta`, at the screen point — `f64`, a
/// ranking estimate only (the shipped cut is derived exactly). `None` when `f0` is out of band
/// or the cut is empty. The cut's coefficients in original space equal these up to sign, so
/// the norm, the violation and hence the efficacy are the same in both spaces.
pub(super) fn screen_efficacy(
    terms: &[ScreenTerm],
    b: f64,
    delta: f64,
    f0_tau: f64,
) -> Option<f64> {
    let beta = b / delta;
    let f0 = beta - beta.floor();
    if !(f0_tau..=1.0 - f0_tau).contains(&f0) {
        return None;
    }
    let one_minus_f0 = 1.0 - f0;
    let (mut activity, mut norm2) = (0.0f64, 0.0f64);
    for t in terms {
        let a = t.a / delta;
        let c = if t.integral {
            let fl = a.floor();
            fl + ((a - fl) - f0).max(0.0) / one_minus_f0
        } else if a < 0.0 {
            a / one_minus_f0
        } else {
            0.0
        };
        activity += c * t.y;
        norm2 += c * c;
    }
    (norm2 > 0.0).then(|| (activity - beta.floor()) / norm2.sqrt())
}

/// The c-MIR divisor search (Marchand & Wolsey 2001) in plain `f64`, on the base inequality
/// `Σ coefs·x ≤ rhs` complemented exactly as [`BaseRow::from_le_row`] will complement it: try
/// the MIR function on the row divided by `δ = 1` and by each distinct `|a_j|` of an integer
/// term strictly inside its bounds, then halve the best `δ` three times. Returns the best
/// `(δ, efficacy)` when that efficacy reaches `min_efficacy`, else `None` — so the exact
/// derivation (the expensive part) runs only on rows that can yield a cut the manager would
/// consider. A screen verdict never decides validity: the shipped cut is derived exactly.
#[must_use]
pub fn screen_cmir(
    lp: &Lp,
    cols: &[usize],
    coefs: &[f64],
    rhs: f64,
    x_star: &[f64],
    f0_tau: f64,
    min_efficacy: f64,
) -> Option<(f64, f64)> {
    let mut terms: Vec<ScreenTerm> = Vec::with_capacity(cols.len());
    let mut b = rhs;
    let mut any_integral = false;
    for (&j, &a) in cols.iter().zip(coefs) {
        if a == 0.0 {
            continue;
        }
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        let (coef, y, bound) = match choose_complement(lo, hi, x_star[j])? {
            Complement::AtLower(l) => {
                b -= a * l;
                (a, x_star[j] - l, l)
            }
            Complement::AtUpper(u) => {
                b -= a * u;
                (-a, u - x_star[j], u)
            }
        };
        let integral = lp.is_integer(j) && bound.fract() == 0.0;
        any_integral |= integral;
        terms.push(ScreenTerm {
            a: coef,
            y: y.max(0.0),
            y_ub: hi - lo,
            integral,
        });
    }
    if !any_integral || !b.is_finite() {
        return None; // no integrality to exploit: the MIR cut is no stronger than the row
    }
    let mut deltas: Vec<f64> = Vec::with_capacity(MAX_DIVISORS + 1);
    deltas.push(1.0);
    for t in &terms {
        if deltas.len() > MAX_DIVISORS {
            break;
        }
        // Only integer terms strictly inside their bounds at the point propose a divisor: one at
        // a bound contributes nothing to the violation whatever its rounded coefficient.
        let d = t.a.abs();
        if t.integral && t.y > 0.0 && t.y < t.y_ub && d > 0.0 && !deltas.contains(&d) {
            deltas.push(d);
        }
    }
    let mut best: Option<(f64, f64)> = None;
    for &d in &deltas {
        if let Some(e) = screen_efficacy(&terms, b, d, f0_tau)
            && best.is_none_or(|(_, be)| e > be)
        {
            best = Some((d, e));
        }
    }
    let (mut best_d, mut best_e) = best?;
    let mut d = best_d;
    for _ in 0..DIVISOR_HALVINGS {
        d *= 0.5;
        if let Some(e) = screen_efficacy(&terms, b, d, f0_tau)
            && e > best_e
        {
            (best_d, best_e) = (d, e);
        }
    }
    (best_e >= min_efficacy).then_some((best_d, best_e))
}

/// One term of the complemented base row (exact).
#[derive(Debug, Clone)]
struct Term {
    /// The variable: a structural column `j < n`, or the logical `s_i = A_i·x` of row `i` as
    /// `n + i` (a row combination's base row carries logicals; a single row's never does).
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
            // a free variable rejects the row (no big-M synthesis in v1)
            let complement = choose_complement(lo, hi, x_star[j])?;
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
            let integral = lp.is_integer(j) && bound.fract() == 0.0;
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
        self.mir_cut_scaled(lp, params, 1.0)
    }

    /// The base row of a **row combination** — the identity `Σ_i λ_i·(A_i·x − s_i) = 0` over the
    /// structural columns `x` and the row logicals `s_i = A_i·x ∈ [row_lower_i, row_upper_i]` of
    /// `lp`, for any multipliers `λ` (sparse `(row, λ_i)`, rows distinct). A tableau row of an
    /// optimal basis is exactly this with `λ` a row of `B⁻¹` (Gomory 1960), and the identity holds
    /// for **every** `λ` — so an inexact `λ` costs strength, never validity: the structural
    /// coefficients `Σ_i λ_i·A_ij` are summed exactly.
    ///
    /// Each variable is complemented at the bound nearer its value (`x_star`, `s_star` — the row
    /// activities at `x_star`); a row logical is integral when `row_integral[i]` (every column
    /// integer, every coefficient integral). A fixed variable (`lo == hi`) moves its constant
    /// `a·lo` to the right-hand side, and terms with `|coef| ≤ tiny·max|coef|` are relaxed away
    /// exactly through their bound (a positive coefficient of a nonnegative variable is dropped;
    /// a negative one moves `|coef|·range` into the right-hand side) — the noise an inexact `λ`
    /// leaves on the other basic columns. `None` when a free variable carries a nonzero
    /// coefficient that cannot be relaxed away.
    #[must_use]
    pub fn from_combination(
        lp: &Lp,
        rows: &RowView,
        lambda: &[(usize, f64)],
        x_star: &[f64],
        s_star: &[f64],
        row_integral: &[bool],
        tiny: f64,
    ) -> Option<Self> {
        let n = lp.num_cols();
        let mut alpha: BTreeMap<usize, Dyadic> = BTreeMap::new();
        for &(i, l) in lambda {
            if l == 0.0 {
                continue;
            }
            let (cols, vals) = rows.row(i);
            for (&j, &a) in cols.iter().zip(vals) {
                alpha
                    .entry(j)
                    .or_insert_with(Dyadic::zero)
                    .add_product(l, a);
            }
        }
        // (col, coef, lo, hi, value, integral) of every candidate term, extended index space.
        let mut raw: Vec<(usize, BigRational, f64, f64, f64, bool)> =
            Vec::with_capacity(alpha.len() + lambda.len());
        for (j, a) in alpha {
            let a = a.to_rational();
            if !a.is_zero() {
                let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
                raw.push((j, a, lo, hi, x_star[j], lp.is_integer(j)));
            }
        }
        for &(i, l) in lambda {
            if l != 0.0 {
                let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
                raw.push((n + i, -rat(l), lo, hi, s_star[i], row_integral[i]));
            }
        }
        let max_abs = raw
            .iter()
            .map(|t| t.1.to_f64().unwrap_or(f64::INFINITY).abs())
            .fold(0.0f64, f64::max);
        let mut terms = Vec::with_capacity(raw.len());
        let mut b = BigRational::zero();
        for (col, a, lo, hi, value, is_int) in raw {
            if lo == hi {
                // Fixed: the term is the constant a·lo — it moves to the right-hand side (its
                // complemented variable is identically 0, the term itself is not).
                b -= &a * rat(lo);
                continue;
            }
            let tiny_term = a.to_f64().unwrap_or(f64::INFINITY).abs() <= tiny * max_abs;
            if tiny_term {
                // Σ rest + a·v ≤ b with v ∈ [lo, hi] ⇒ Σ rest ≤ b − min(a·v): exact relaxation.
                if a.is_positive() && lo.is_finite() {
                    b -= &a * rat(lo);
                    continue;
                }
                if a.is_negative() && hi.is_finite() {
                    b -= &a * rat(hi);
                    continue;
                }
            }
            let complement = choose_complement(lo, hi, value)?;
            let (coef, bound) = match complement {
                Complement::AtLower(l) => {
                    b -= &a * rat(l);
                    (a, l)
                }
                Complement::AtUpper(u) => {
                    b -= &a * rat(u);
                    (-a, u)
                }
            };
            terms.push(Term {
                col,
                coef,
                complement,
                integral: is_int && bound.fract() == 0.0,
            });
        }
        Some(Self { terms, rhs: b })
    }

    /// [`mir_cut`](Self::mir_cut) on the base row divided by `delta > 0` — the c-MIR step
    /// (Marchand & Wolsey 2001). Dividing a valid inequality by a positive number leaves it
    /// valid, and the division is exact (`delta` is a dyadic rational like every `f64`), so the
    /// cut keeps the exact-derivation guarantee. [`screen_cmir`] picks `delta`.
    #[must_use]
    pub fn mir_cut_scaled(&self, lp: &Lp, params: &MirParams, delta: f64) -> Option<Cut> {
        self.mir_cut_with_rows(lp, None, params, delta)
    }

    /// [`mir_cut_scaled`](Self::mir_cut_scaled) for a base row that may carry row logicals
    /// ([`from_combination`](Self::from_combination)): each logical's cut coefficient is
    /// substituted back through its row (`s_i = A_i·x`, exact) using `rows`, `lp`'s rows. A base
    /// row with logicals and no `rows` yields no cut.
    #[must_use]
    pub fn mir_cut_with_rows(
        &self,
        lp: &Lp,
        rows: Option<&RowView>,
        params: &MirParams,
        delta: f64,
    ) -> Option<Cut> {
        if !(delta.is_finite() && delta > 0.0) {
            return None;
        }
        let scaled = |v: &BigRational| {
            if delta == 1.0 {
                v.clone()
            } else {
                v / rat(delta)
            }
        };
        let beta = scaled(&self.rhs);
        let f0 = &beta - beta.floor();
        if f0 < rat(params.f0_tau) || f0 > rat(1.0 - params.f0_tau) {
            return None;
        }
        let one_minus_f0 = BigRational::from_integer(1.into()) - &f0;

        // MIR coefficients in complemented space — exact.
        let mut c_terms: Vec<(usize, BigRational, Complement)> =
            Vec::with_capacity(self.terms.len());
        for t in &self.terms {
            let a = scaled(&t.coef);
            let c = if t.integral {
                let fl = a.floor();
                let f_j = &a - &fl;
                if f_j > f0 {
                    fl + (f_j - &f0) / &one_minus_f0
                } else {
                    fl
                }
            } else if a.is_negative() {
                &a / &one_minus_f0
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
        // y = u − x ⇒ −c·x, rhs −= c·u. A row logical's coefficient is then substituted through
        // its row, s_i = Σ_j A_ij·x_j — exact, so the cut stays a valid x-space inequality.
        let n = lp.num_cols();
        let mut rhs_exact = beta.floor();
        let mut signed: Vec<(usize, BigRational)> = Vec::with_capacity(c_terms.len());
        for (col, c, complement) in c_terms {
            signed.push(match complement {
                Complement::AtLower(l) => {
                    rhs_exact += &c * rat(l);
                    (col, c)
                }
                Complement::AtUpper(u) => {
                    rhs_exact -= &c * rat(u);
                    (col, -c)
                }
            });
        }
        let acc = if signed.iter().any(|(col, _)| *col >= n) {
            substitute_logicals(&signed, n, rows?, &one_minus_f0)?
        } else {
            signed.into_iter().collect::<BTreeMap<usize, BigRational>>()
        };
        // Coefficients below `min_coef` are relaxed away exactly through their bound, never
        // dropped: Σ rest + c·x ≤ r with x ∈ [lo, hi] ⇒ Σ rest ≤ r − min(c·x). A coefficient
        // whose needed bound is infinite refuses the cut instead.
        let min_coef = rat(params.min_coef);
        let mut exact: Vec<(usize, BigRational)> = Vec::with_capacity(acc.len());
        for (col, c) in acc {
            if c.is_zero() {
                continue;
            }
            if c.abs() < min_coef {
                let (lo, hi) = (lp.col_lower[col], lp.col_upper[col]);
                let bound = if c.is_positive() { lo } else { hi };
                if !bound.is_finite() {
                    return None;
                }
                rhs_exact -= &c * rat(bound);
                continue;
            }
            exact.push((col, c));
        }
        if exact.is_empty() {
            return None;
        }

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
            // trusting) if a few steps don't get there. A free column (reachable through a
            // substituted row logical) gets the downward direction and then refuses any nonzero
            // error below — only an exactly representable coefficient survives on it.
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
                return None; // exact coefficients below it were relaxed away above; refuse the rest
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

/// The structural coefficients of a cut that carries row logicals (`col ≥ n`): each logical's
/// coefficient substituted through its row, `s_i = Σ_j A_ij·x_j`, and added to the structural
/// ones — exactly. Only a row combination at divisor 1 carries logicals, and there every MIR
/// coefficient times `1 − f0` is dyadic (the base row, `f0` and the bounds all are), so the
/// per-nonzero sums run on [`Dyadic`] integers and each column divides by `1 − f0` once. A
/// coefficient that is not dyadic after the scaling refuses the cut (`None`), which cannot
/// happen for a divisor of 1.
fn substitute_logicals(
    signed: &[(usize, BigRational)],
    n: usize,
    rows: &RowView,
    one_minus_f0: &BigRational,
) -> Option<BTreeMap<usize, BigRational>> {
    let mut acc: BTreeMap<usize, Dyadic> = BTreeMap::new();
    for (col, c) in signed {
        let scaled = Dyadic::from_rational(&(c * one_minus_f0))?;
        if *col < n {
            let slot = acc.entry(*col).or_insert_with(Dyadic::zero);
            slot.add_raw(scaled.m, scaled.e);
        } else {
            let (cols, vals) = rows.row(col - n);
            for (&j, &a) in cols.iter().zip(vals) {
                acc.entry(j)
                    .or_insert_with(Dyadic::zero)
                    .add_scaled(&scaled, a);
            }
        }
    }
    Some(
        acc.into_iter()
            .map(|(j, d)| (j, d.to_rational() / one_minus_f0))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{LpBuilder, VarType};

    /// `Dyadic` sums of `f64` products agree exactly with `BigRational` arithmetic — signs,
    /// zeros, subnormals, and exponents far apart — and round-trip through `from_rational`.
    #[test]
    fn dyadic_sums_are_exact() {
        let vals = [
            1.0,
            -3.5,
            0.1,
            1e-300,
            -2.5e-310,
            7.0e15,
            -1.0 / 3.0,
            0.0,
            123_456.789,
            f64::MIN_POSITIVE,
        ];
        let mut d = Dyadic::zero();
        let mut r = BigRational::zero();
        for (k, &a) in vals.iter().enumerate() {
            for &b in &vals[k..] {
                d.add_product(a, b);
                r += rat(a) * rat(b);
                assert_eq!(d.to_rational(), r, "after {a} × {b}");
            }
        }
        let back = Dyadic::from_rational(&r).expect("a sum of f64 products is dyadic");
        assert_eq!(back.to_rational(), r);
        let third = BigRational::new(BigInt::from(1), BigInt::from(3));
        assert!(Dyadic::from_rational(&third).is_none());
        let mut s = Dyadic::zero();
        s.add_scaled(&back, -0.75);
        assert_eq!(s.to_rational(), &r * rat(-0.75));
    }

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

    /// A fixed variable inside a row combination contributes the constant `a·lo`, not nothing:
    /// `x − z ≤ 0.5` with `z` fixed at 1 is `x ≤ 1.5`, so the MIR cut is `x ≤ 1`. Dropping the
    /// fixed term instead yields `x ≤ 0`, which removes the feasible point `x = 1`.
    #[test]
    fn a_fixed_variable_in_a_combination_keeps_its_constant() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 3.0);
        let z = b.add_var("z", 0.0, 1.0, 1.0);
        b.add_constraint("r", &[(x, 1.0), (z, -1.0)], f64::NEG_INFINITY, 0.5);
        let mut lp = b.build().unwrap();
        lp.col_type[0] = VarType::Integer;
        let rows = RowView::new(&lp);
        let (x_star, s_star) = ([1.5, 1.0], [0.5]);
        let base =
            BaseRow::from_combination(&lp, &rows, &[(0, 1.0)], &x_star, &s_star, &[false], 1e-9)
                .expect("no free variable");
        let cut = base
            .mir_cut_with_rows(&lp, Some(&rows), &MirParams::default(), 1.0)
            .expect("f0 = 0.5 is in band");
        assert!(
            cut.violation(&x_star) > 0.4,
            "the cut must separate x* = 1.5: {cut:?}"
        );
        for xv in 0..=1 {
            let p = [f64::from(xv), 1.0];
            assert!(
                cut.violation(&p) <= 0.0,
                "the cut removes x = {xv}: {cut:?}"
            );
        }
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
