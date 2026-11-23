//! The MIR core: the mixed-integer-rounding function applied to a single **bound-complemented**
//! row, plus the bound substitution that produces that row from an original constraint and maps the
//! resulting cut back to original space.
//!
//! One engine, several row sources: this module is the shared core. The original-row separator
//! feeds it single rows (c-MIR); the aggregation separator ([`super::aggregate`]) and the GMI
//! separator ([`super::gmi`]) feed it row combinations, whose logicals are substituted back
//! through their rows.
//!
//! ## Numerical honesty: exact derivation, outward rounding
//!
//! A floating-point Gomory/MIR derivation is the classic way a solver silently cuts off the true
//! optimum — the very first exact-oracle battery caught a `1/(1−f0)` coefficient whose f64
//! rounding made the cut rationally invalid at a tight feasible point. So this module derives the
//! cut **exactly**: every f64 in the model is a dyadic rational, the base row is held in dyadic
//! rationals (sums and products of f64s stay dyadic) and the MIR function runs on shifted integers
//! (the cut multiplied by
//! `δ·(1 − f0)`, which keeps every quantity dyadic; root-only work, never on the per-node hot
//! path), and the final cut is rounded
//! **outward** into f64 (the numerically-safe-cuts construction, Cook–Dash–Fukasawa–Goycoolea):
//! coefficients round to nearest — with *directed* rounding where a variable's box is open on the
//! unsafe side — and the RHS absorbs the exact worst-case rounding error over the box, rounded
//! up. The shipped f64 cut is therefore **provably valid**, and `tests/it/cut_validity.rs` checks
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
use super::dyadic::Dyadic;
use crate::lp::Model;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// Generation-side rejection thresholds (scoping §3). All carry-defaulted; tunable when the
/// benchmark pulls a knob, never silently.
#[derive(Debug, Clone, Copy)]
pub struct MirParams {
    /// `f0` must be at least `f0_tau`, and for a GMI cut at most `1 − f0_tau`: an RHS too close
    /// to integral yields a cut that is numerically indistinguishable from the Chvátal round-down
    /// and explodes `1/(1−f0)`.
    pub f0_tau: f64,
    /// A c-MIR cut's `f0` must be at most this (single-row and aggregated c-MIR; GMI keeps
    /// `1 − f0_tau`). On a flow-balance row divided by an arc capacity `u`, a sink of demand `d`
    /// gives `f0 = 1 − d/u`, so small demands under a large capacity sit close to 1; the dynamism
    /// cap still bounds the cut's coefficients. `0.999`, fitted on a synthetic fixed-charge
    /// network corpus (the 2026-10-02 c-MIR f0-limit fit) together with cut aggregation; GMI
    /// keeps its symmetric window. Past it a c-MIR cut in which no term takes the `1/(1 − f0)`
    /// factor is the Chvátal–Gomory rounding and is still derived, when the slack the rounding
    /// removes clears [`rounding_min_slack`](Self::rounding_min_slack) (see
    /// [`F0Band::rounding_min_slack`]).
    pub cmir_f0_max: f64,
    /// The least slack, `(1 − f0)·δ` in the unscaled row, that a rounding cut past
    /// [`cmir_f0_max`](Self::cmir_f0_max) may remove, relative to `max(1, |b|)`: the MIP's
    /// feasibility tolerance. Rounding `β` down to `⌊β⌋` cuts off every point whose integral
    /// activity lies in `(⌊β⌋, β]`, and a point that violates the base row by no more than the
    /// tolerance is feasible to the search. With the slack below it, a right-hand side a
    /// rounding error under an integer would turn such points into cut-off ones. `1e-6`, the
    /// default of `mip::Options::feas_tol`, which the root loop passes in.
    pub rounding_min_slack: f64,
    /// Reject a derived cut whose `max|coef| / min-nonzero|coef|` exceeds this dynamism cap.
    pub max_dynamism: f64,
    /// Reject a derived cut carrying any nonzero coefficient with magnitude below this — we do
    /// NOT drop tiny coefficients (that is the cleanup path other solvers take; we refuse).
    pub min_coef: f64,
    /// Reject a derived cut whose RHS magnitude exceeds this.
    pub max_rhs: f64,
    /// Also derive the lifted cover cut of each base row c-MIR derives from, as a candidate
    /// beside the c-MIR cut (the `cover` module: lifted knapsack and flow covers).
    pub cover_cuts: bool,
    /// With [`cover_cuts`](Self::cover_cuts), each base row gives one cut, the more efficacious
    /// of its cover and its c-MIR cut, as SCIP's aggregation separator and HiGHS's cut
    /// generation decide; otherwise its cover joins the round beside its c-MIR cut.
    pub cover_compete: bool,
    /// With [`cover_cuts`](Self::cover_cuts), how a base row's cover is chosen
    /// ([`CoverChoice`]).
    pub cover_choice: CoverChoice,
    /// Single-row c-MIR runs the **complementation step** of the heuristic (Marchand & Wolsey
    /// 2001) after its divisor search, from the best divisor whatever its efficacy: each
    /// integer column strictly inside a finite box is complemented at its other bound when
    /// that raises the efficacy (`complement_step`). The aggregated screen always runs it.
    pub cmir_flips: bool,
    /// Aggregated c-MIR: rows eliminated into one start row at most (the path's length after its
    /// start row). [`MAX_AGGREGATIONS`](super::aggregate::MAX_AGGREGATIONS) by default.
    pub aggregation_max_steps: usize,
    /// Aggregated c-MIR: cuts a start row's path may give, one from each combination along it
    /// whose screen reaches the efficacy floor; `1` ends the path at its first cut.
    pub aggregation_cuts_per_path: usize,
}

/// How a base row's cover is chosen from its knapsack items, at the separation point `v`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoverChoice {
    /// Items at their upper bound first, then by contribution `v_j·a_j`.
    #[default]
    Value,
    /// Items by `(1 − v_j)/a_j`, least first: the greedy solution of the knapsack relaxation
    /// `min Σ (1 − v_j)·z_j` subject to `Σ a_j·z_j > b`, which finds the most violated cover
    /// inequality (Crowder, Johnson and Padberg 1983).
    Knapsack,
}

impl Default for MirParams {
    fn default() -> Self {
        Self {
            f0_tau: 0.01,
            cmir_f0_max: 0.999,
            max_dynamism: 1e6,
            min_coef: 1e-9,
            max_rhs: 1e8,
            rounding_min_slack: 1e-6,
            cover_cuts: false,
            cover_compete: false,
            aggregation_max_steps: super::aggregate::MAX_AGGREGATIONS,
            aggregation_cuts_per_path: 1,
            cover_choice: CoverChoice::Value,
            cmir_flips: false,
        }
    }
}

impl MirParams {
    /// The `f0` band of a GMI cut: `[f0_tau, 1 − f0_tau]`.
    #[must_use]
    pub fn gmi_band(&self) -> F0Band {
        F0Band {
            lo: self.f0_tau,
            hi: 1.0 - self.f0_tau,
            rounding_min_slack: None,
        }
    }

    /// The `f0` band of a c-MIR cut, single-row or aggregated: `[f0_tau, cmir_f0_max]`, and
    /// past `cmir_f0_max` the rounding cut alone.
    #[must_use]
    pub fn cmir_band(&self) -> F0Band {
        F0Band {
            lo: self.f0_tau,
            hi: self.cmir_f0_max,
            rounding_min_slack: Some(self.rounding_min_slack),
        }
    }
}

/// The closed interval an MIR cut's `f0`, the fractional part of its scaled right-hand side,
/// must lie in for the cut to be derived.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct F0Band {
    pub lo: f64,
    pub hi: f64,
    /// Whether an `f0` in `(hi, 1)` still yields a cut when no term takes the `1/(1 − f0)`
    /// factor — every integer term has `f_j ≤ f0` and no continuous term is negative — and with
    /// what least slack. That cut is the Chvátal–Gomory rounding `Σ ⌊a_j⌋·y_j ≤ ⌊β⌋`, whose
    /// coefficients do not grow as `f0 → 1`; what remains to guard is the slack it removes,
    /// `(1 − f0)·δ`, which must be at least this times `max(1, |b|)`
    /// ([`MirParams::rounding_min_slack`]). `Some` for c-MIR, `None` for GMI.
    pub rounding_min_slack: Option<f64>,
}

impl F0Band {
    /// Whether the MIR cut of `Σ terms ≤ b` divided by `delta`, whose scaled right-hand side has
    /// fractional part `f0`, is in the band — in `f64`, for the screen and the estimate; the exact
    /// derivation applies the same rule in rational arithmetic. Past [`hi`](Self::hi) only the
    /// rounding cut qualifies (see [`rounding_min_slack`](Self::rounding_min_slack)).
    pub(super) fn admits(&self, terms: &[ScreenTerm], b: f64, delta: f64, f0: f64) -> bool {
        if f0 < self.lo {
            return false;
        }
        if f0 <= self.hi {
            return true;
        }
        self.rounding_min_slack
            .is_some_and(|slack| (1.0 - f0) * delta >= slack * b.abs().max(1.0))
            && terms.iter().all(|t| {
                let a = t.a / delta;
                if t.integral {
                    a - a.floor() <= f0
                } else {
                    a >= 0.0
                }
            })
    }
}

/// A cut in **original variable space**: `Σ coefs[k]·x[cols[k]] ≤ rhs`. Sparse, columns strictly
/// increasing. Validity is *provable*, not asymptotic — the derivation is exact and the f64
/// rounding is outward (see the module docs); `tests/it/cut_validity.rs` is the arm that checks it.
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
    /// The variable: a structural column `j < n`, or row `i`'s logical as `n + i`.
    pub(super) col: usize,
    /// Coefficient of the nonnegative variable in the complemented row.
    pub(super) a: f64,
    /// The complemented variable's value at the separation point.
    pub(super) y: f64,
    /// The complemented variable's upper bound (`u − l`, possibly `+∞`).
    pub(super) y_ub: f64,
    pub(super) integral: bool,
    /// The variable is complemented at its upper bound (`y = u − v`); otherwise at its lower
    /// (`y = v − l`).
    pub(super) upper: bool,
}

/// Efficacy of the MIR cut of `Σ a·y ≤ b`, scaled by `1/delta`, at the screen point — `f64`, a
/// ranking estimate only (the shipped cut is derived exactly). `None` when `f0` is out of band
/// or the cut is empty. The cut's coefficients in original space equal these up to sign, so
/// the norm, the violation and hence the efficacy are the same in both spaces.
pub(super) fn screen_efficacy(
    terms: &[ScreenTerm],
    b: f64,
    delta: f64,
    band: F0Band,
) -> Option<f64> {
    let beta = b / delta;
    let f0 = beta - beta.floor();
    if !band.admits(terms, b, delta, f0) {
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
    lp: &Model,
    cols: &[usize],
    coefs: &[f64],
    rhs: f64,
    x_star: &[f64],
    band: F0Band,
    min_efficacy: f64,
) -> Option<(f64, f64)> {
    let mut terms = Vec::with_capacity(cols.len());
    screen_cmir_terms(lp, cols, coefs, rhs, x_star, band, min_efficacy, &mut terms)
        .map(|(delta, efficacy, _)| (delta, efficacy))
}

/// [`screen_cmir`], leaving the complemented row in `terms` and returning its right-hand side
/// beside the divisor and the efficacy, for the cut's estimate ([`Estimator::estimate`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn screen_cmir_terms(
    lp: &Model,
    cols: &[usize],
    coefs: &[f64],
    rhs: f64,
    x_star: &[f64],
    band: F0Band,
    min_efficacy: f64,
    terms: &mut Vec<ScreenTerm>,
) -> Option<(f64, f64, f64)> {
    terms.clear();
    let mut b = rhs;
    let mut any_integral = false;
    for (&j, &a) in cols.iter().zip(coefs) {
        if a == 0.0 {
            continue;
        }
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        let (coef, y, bound, upper) = match choose_complement(lo, hi, x_star[j])? {
            Complement::AtLower(l) => {
                b -= a * l;
                (a, x_star[j] - l, l, false)
            }
            Complement::AtUpper(u) => {
                b -= a * u;
                (-a, u - x_star[j], u, true)
            }
        };
        let integral = lp.is_integer(j) && bound.fract() == 0.0;
        any_integral |= integral;
        terms.push(ScreenTerm {
            col: j,
            a: coef,
            y: y.max(0.0),
            y_ub: hi - lo,
            integral,
            upper,
        });
    }
    if !any_integral || !b.is_finite() {
        return None; // no integrality to exploit: the MIR cut is no stronger than the row
    }
    best_divisor(terms, b, band, min_efficacy).map(|(delta, efficacy)| (delta, efficacy, b))
}

/// [`screen_cmir_terms`] with the heuristic's complementation step ([`complement_step`]), which
/// starts from the best divisor whatever its efficacy, as the aggregated screen's does. Returns
/// the divisor, the efficacy, the right-hand side of the row as `terms` now holds it, and the
/// columns whose complement the step changed; the exact derivation applies those with
/// [`BaseRow::flip`].
#[allow(clippy::too_many_arguments)]
pub(super) fn screen_cmir_flips(
    lp: &Model,
    cols: &[usize],
    coefs: &[f64],
    rhs: f64,
    x_star: &[f64],
    band: F0Band,
    min_efficacy: f64,
    terms: &mut Vec<ScreenTerm>,
) -> Option<(f64, f64, f64, Vec<usize>)> {
    // The row complemented at the nearer bounds; the divisor found there is dropped.
    let b = match screen_cmir_terms(lp, cols, coefs, rhs, x_star, band, f64::NEG_INFINITY, terms) {
        Some((_, _, b)) => b,
        // No divisor gives a cut at the nearer bounds: the row is still tried from its
        // complemented form when it holds an integer term.
        None if terms.iter().any(|t| t.integral) => complemented_rhs(lp, cols, coefs, rhs, x_star)?,
        None => return None,
    };
    let (delta, eff) = best_divisor(terms, b, band, f64::NEG_INFINITY)?;
    let (b, eff, flipped) = complement_step(terms, b, delta, band, eff);
    (eff >= min_efficacy).then_some((delta, eff, b, flipped))
}

/// The right-hand side of a row complemented at its nearer bounds, as [`screen_cmir_terms`]
/// computes it; `None` when a column has no finite bound to complement at.
fn complemented_rhs(
    lp: &Model,
    cols: &[usize],
    coefs: &[f64],
    rhs: f64,
    x_star: &[f64],
) -> Option<f64> {
    let mut b = rhs;
    for (&j, &a) in cols.iter().zip(coefs) {
        if a == 0.0 {
            continue;
        }
        b -= a * match choose_complement(lp.col_lower[j], lp.col_upper[j], x_star[j])? {
            Complement::AtLower(l) => l,
            Complement::AtUpper(u) => u,
        };
    }
    b.is_finite().then_some(b)
}

/// The c-MIR divisor search (Marchand & Wolsey 2001) over a complemented base row
/// `Σ terms ≤ b` in `f64`: the MIR function on the row divided by `δ = 1` and by each distinct
/// `|a_j|` of an integer term strictly inside its bounds, then three halvings of the best `δ`.
/// Returns the best `(δ, efficacy)` when that efficacy reaches `min_efficacy`. A ranking
/// estimate only: the shipped cut is derived exactly for the chosen `δ`.
pub(super) fn best_divisor(
    terms: &[ScreenTerm],
    b: f64,
    band: F0Band,
    min_efficacy: f64,
) -> Option<(f64, f64)> {
    let mut deltas: Vec<f64> = Vec::with_capacity(MAX_DIVISORS + 1);
    deltas.push(1.0);
    for t in terms {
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
        if let Some(e) = screen_efficacy(terms, b, d, band)
            && best.is_none_or(|(_, be)| e > be)
        {
            best = Some((d, e));
        }
    }
    let (mut best_d, mut best_e) = best?;
    let mut d = best_d;
    for _ in 0..DIVISOR_HALVINGS {
        d *= 0.5;
        if let Some(e) = screen_efficacy(terms, b, d, band)
            && e > best_e
        {
            (best_d, best_e) = (d, e);
        }
    }
    (best_e >= min_efficacy).then_some((best_d, best_e))
}

/// The complementation step of the c-MIR heuristic (Marchand & Wolsey 2001), in `f64` at the
/// chosen divisor `delta`: each integer term strictly inside a finite box, largest complemented
/// value first, is complemented at its other bound, and the change is kept when it raises the
/// screened efficacy. Complementing `y = u − l − y'` turns the term `a·y` into `−a·y'` and moves
/// `a·(u − l)` to the right-hand side. Returns the right-hand side, the efficacy and the columns
/// whose complement was changed; `terms` is left complemented as returned.
pub(super) fn complement_step(
    terms: &mut [ScreenTerm],
    mut b: f64,
    delta: f64,
    band: F0Band,
    mut best: f64,
) -> (f64, f64, Vec<usize>) {
    let mut order: Vec<usize> = (0..terms.len())
        .filter(|&k| {
            let t = &terms[k];
            t.integral && t.y_ub.is_finite() && t.y > 0.0 && t.y < t.y_ub
        })
        .collect();
    order.sort_by(|&p, &q| terms[q].y.total_cmp(&terms[p].y).then(p.cmp(&q)));
    let mut flipped = Vec::new();
    for k in order {
        let t = terms[k];
        terms[k] = ScreenTerm {
            a: -t.a,
            y: t.y_ub - t.y,
            upper: !t.upper,
            ..t
        };
        let b_new = b - t.a * t.y_ub;
        match screen_efficacy(terms, b_new, delta, band) {
            Some(e) if e > best => {
                best = e;
                b = b_new;
                flipped.push(t.col);
            }
            _ => terms[k] = t,
        }
    }
    (b, best, flipped)
}

/// The `f64` estimate of a screened MIR cut in the structural columns: the vector the manager's
/// efficacy and parallelism read before the round derives a cut exactly
/// ([`super::manager::Screened`]). Each term's MIR coefficient is un-complemented, and a row
/// logical's (`n + i`) is substituted through its row. Dense scratch over the columns, reused
/// from candidate to candidate.
pub(super) struct Estimator {
    acc: Vec<f64>,
    seen: Vec<bool>,
    touched: Vec<usize>,
    /// The last estimate's nonzero coefficients, columns ascending.
    pub(super) cols: Vec<usize>,
    pub(super) coefs: Vec<f64>,
}

impl Estimator {
    /// Scratch for cuts over `n` structural columns.
    pub(super) fn new(n: usize) -> Self {
        Estimator {
            acc: vec![0.0; n],
            seen: vec![false; n],
            touched: Vec::new(),
            cols: Vec::new(),
            coefs: Vec::new(),
        }
    }

    fn add(&mut self, j: usize, v: f64) {
        if !self.seen[j] {
            self.seen[j] = true;
            self.touched.push(j);
        }
        self.acc[j] += v;
    }

    /// Estimate the MIR cut of `Σ terms ≤ b` divided by `delta`, in [`screen_efficacy`]'s
    /// arithmetic: fills [`cols`](Self::cols) and [`coefs`](Self::coefs) with its structural
    /// coefficients and returns its efficacy at the screen point, `violation / ‖a‖₂` over the
    /// structural columns — the manager's measure ([`Cut::efficacy`]). A row logical's term needs
    /// `rows`, the rows the logicals belong to. `None` when `f0` is out of `band`, the cut has no
    /// structural coefficient, or a logical has no row. A ranking estimate only: the cut the round
    /// keeps is derived exactly.
    pub(super) fn estimate(
        &mut self,
        terms: &[ScreenTerm],
        b: f64,
        delta: f64,
        band: F0Band,
        rows: Option<&RowView>,
    ) -> Option<f64> {
        let n = self.acc.len();
        let beta = b / delta;
        let f0 = beta - beta.floor();
        if !band.admits(terms, b, delta, f0) {
            return None;
        }
        let one_minus_f0 = 1.0 - f0;
        let mut activity = 0.0f64;
        let mut ok = true;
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
            if c == 0.0 {
                continue;
            }
            activity += c * t.y;
            // y = v − l carries c onto v; y = u − v carries −c.
            let signed = if t.upper { -c } else { c };
            if t.col < n {
                self.add(t.col, signed);
            } else if let Some(rows) = rows {
                let (cols, vals) = rows.row(t.col - n);
                for (&j, &v) in cols.iter().zip(vals) {
                    self.add(j, signed * v);
                }
            } else {
                ok = false;
                break;
            }
        }
        self.touched.sort_unstable();
        self.cols.clear();
        self.coefs.clear();
        let mut norm2 = 0.0f64;
        for &j in &self.touched {
            let v = self.acc[j];
            if v != 0.0 {
                self.cols.push(j);
                self.coefs.push(v);
                norm2 += v * v;
            }
            self.acc[j] = 0.0;
            self.seen[j] = false;
        }
        self.touched.clear();
        if !ok || norm2 == 0.0 {
            return None;
        }
        let efficacy = (activity - beta.floor()) / norm2.sqrt();
        efficacy.is_finite().then_some(efficacy)
    }
}

/// One term of the complemented base row (exact).
#[derive(Debug, Clone)]
pub(super) struct Term {
    /// The variable: a structural column `j < n`, or the logical `s_i = A_i·x` of row `i` as
    /// `n + i` (a row combination's base row carries logicals; a single row's never does).
    pub(super) col: usize,
    /// Coefficient of the nonnegative variable in the complemented row — exact.
    pub(super) coef: Dyadic,
    pub(super) complement: Complement,
    /// Whether integrality may be EXPLOITED for this term. An integer variable whose chosen
    /// bound is non-integral is treated as continuous — exploiting less integrality than exists
    /// is always a valid relaxation; claiming more never is.
    pub(super) integral: bool,
}

/// A single base inequality `Σ terms ≤ rhs` in complemented (all-nonnegative) space, held
/// exactly, remembering how to map a derived cut back to original variables.
#[derive(Debug, Clone)]
pub struct BaseRow {
    terms: Vec<Term>,
    rhs: Dyadic,
}

impl BaseRow {
    /// The complemented terms, `Σ terms ≤ rhs`.
    pub(super) fn terms(&self) -> &[Term] {
        &self.terms
    }

    /// The complemented right-hand side, exact.
    pub(super) fn rhs(&self) -> &Dyadic {
        &self.rhs
    }

    /// Build the complemented base row for one `≤` inequality `Σ coefs[k]·x[cols[k]] ≤ rhs` of
    /// the original model, complementing each variable to the finite bound **nearer `x*`** (the
    /// standard bound-substitution heuristic — it keeps the complemented point small, which is
    /// where the MIR function bites). Returns `None` when a participating variable has no finite
    /// bound on the side we need (v1 rejects such rows — no big-M synthesis).
    #[must_use]
    pub fn from_le_row(
        lp: &Model,
        cols: &[usize],
        coefs: &[f64],
        rhs: f64,
        x_star: &[f64],
    ) -> Option<Self> {
        debug_assert_eq!(cols.len(), coefs.len());
        let mut terms = Vec::with_capacity(cols.len());
        let mut b = Dyadic::from_f64(rhs);
        for (&j, &a) in cols.iter().zip(coefs) {
            if a == 0.0 {
                continue;
            }
            let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
            // a free variable rejects the row (no big-M synthesis in v1)
            let complement = choose_complement(lo, hi, x_star[j])?;
            let a_d = Dyadic::from_f64(a);
            let (coef, bound) = match complement {
                Complement::AtLower(l) => {
                    b.add_product(-a, l);
                    (a_d, l)
                }
                Complement::AtUpper(u) => {
                    b.add_product(-a, u);
                    (a_d.neg(), u)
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

    /// Complement the term of variable `col` (a structural column, or `n + i` for row `i`'s
    /// logical) at its other bound, exactly: `y = (u − l) − y'`, so `c·y` becomes `−c·y'` and
    /// `c·(u − l)` moves to the right-hand side. `false` (and no change) when the row has no such
    /// term or its box is not finite on both sides.
    pub fn flip(&mut self, lp: &Model, col: usize) -> bool {
        let n = lp.num_cols();
        let Some(t) = self.terms.iter_mut().find(|t| t.col == col) else {
            return false;
        };
        let (lo, hi, is_int) = if col < n {
            (lp.col_lower[col], lp.col_upper[col], lp.is_integer(col))
        } else {
            (lp.row_lower[col - n], lp.row_upper[col - n], t.integral)
        };
        if !(lo.is_finite() && hi.is_finite()) {
            return false;
        }
        let range = Dyadic::from_f64(hi).minus(&Dyadic::from_f64(lo));
        self.rhs.sub(&t.coef.mul(&range));
        t.coef = t.coef.neg();
        let (complement, bound) = match t.complement {
            Complement::AtLower(_) => (Complement::AtUpper(hi), hi),
            Complement::AtUpper(_) => (Complement::AtLower(lo), lo),
        };
        t.complement = complement;
        t.integral = is_int && bound.fract() == 0.0;
        true
    }

    /// Apply the MIR function exactly and map the cut back to original space with **outward
    /// rounding** (module docs). `None` = a rejection rule fired (no cut, by design) or the row
    /// yields nothing (`f0` out of band).
    #[must_use]
    pub fn mir_cut(&self, lp: &Model, params: &MirParams) -> Option<Cut> {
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
        lp: &Model,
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
        let mut raw: Vec<(usize, Dyadic, f64, f64, f64, bool)> =
            Vec::with_capacity(alpha.len() + lambda.len());
        for (j, a) in alpha {
            if !a.is_zero() {
                let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
                raw.push((j, a, lo, hi, x_star[j], lp.is_integer(j)));
            }
        }
        for &(i, l) in lambda {
            if l != 0.0 {
                let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
                raw.push((
                    n + i,
                    Dyadic::from_f64(-l),
                    lo,
                    hi,
                    s_star[i],
                    row_integral[i],
                ));
            }
        }
        let max_abs = raw
            .iter()
            .map(|t| t.1.to_f64().abs())
            .fold(0.0f64, f64::max);
        let mut terms = Vec::with_capacity(raw.len());
        let mut b = Dyadic::zero();
        for (col, a, lo, hi, value, is_int) in raw {
            if lo == hi {
                // Fixed: the term is the constant a·lo — it moves to the right-hand side (its
                // complemented variable is identically 0, the term itself is not).
                b.sub(&a.mul_f64(lo));
                continue;
            }
            let tiny_term = a.to_f64().abs() <= tiny * max_abs;
            if tiny_term {
                // Σ rest + a·v ≤ b with v ∈ [lo, hi] ⇒ Σ rest ≤ b − min(a·v): exact relaxation.
                if a.is_positive() && lo.is_finite() {
                    b.sub(&a.mul_f64(lo));
                    continue;
                }
                if a.is_negative() && hi.is_finite() {
                    b.sub(&a.mul_f64(hi));
                    continue;
                }
            }
            let complement = choose_complement(lo, hi, value)?;
            let (coef, bound) = match complement {
                Complement::AtLower(l) => {
                    b.sub(&a.mul_f64(l));
                    (a, l)
                }
                Complement::AtUpper(u) => {
                    b.sub(&a.mul_f64(u));
                    (a.neg(), u)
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
    pub fn mir_cut_scaled(&self, lp: &Model, params: &MirParams, delta: f64) -> Option<Cut> {
        self.mir_cut_with_rows(lp, None, params, params.cmir_band(), delta)
    }

    /// [`mir_cut_scaled`](Self::mir_cut_scaled) for a base row that may carry row logicals
    /// ([`from_combination`](Self::from_combination)): each logical's cut coefficient is
    /// substituted back through its row (`s_i = A_i·x`, exact) using `rows`, `lp`'s rows. A base
    /// row with logicals and no `rows` yields no cut.
    ///
    /// The base row is held in dyadic rationals (every `f64`, and every sum, difference and
    /// product of them, is one), and the derivation runs on them, the cut carried multiplied by
    /// `D = δ·(1 − f0)` until each coefficient's correctly rounded division: no gcd is taken. With
    /// `β = rhs/δ`, `q_b = ⌊β⌋` and `r_b = rhs − δ·q_b`, `D = δ − r_b`: an integer term `a` with
    /// `q = ⌊a/δ⌋` and `r = a − δ·q` gets `q·D + max(r − r_b, 0)`, a negative continuous term gets
    /// `a` itself, and the right-hand side `q_b·D`. The steps, the rejection rules and the
    /// rounding are those of the `BigRational` reference,
    /// [`mir_cut_with_rows_rational`](Self::mir_cut_with_rows_rational), whose cut it returns bit
    /// for bit.
    #[must_use]
    pub fn mir_cut_with_rows(
        &self,
        lp: &Model,
        rows: Option<&RowView>,
        params: &MirParams,
        band: F0Band,
        delta: f64,
    ) -> Option<Cut> {
        if !(delta.is_finite() && delta > 0.0) {
            return None;
        }
        let (rhs, delta_d) = (&self.rhs, Dyadic::from_f64(delta));
        // f0 = r_b/δ: the band compares r_b with δ·lo and δ·hi.
        let q_b = rhs.floor_div(&delta_d);
        let r_b = rhs.minus(&q_b.mul(&delta_d));
        if r_b.compare(&delta_d.mul_f64(band.lo)) == Ordering::Less {
            return None;
        }
        let past_hi = r_b.compare(&delta_d.mul_f64(band.hi)) == Ordering::Greater;
        let d = delta_d.minus(&r_b);
        if past_hi {
            // (1 − f0)·δ = D against the slack times max(|rhs|, 1).
            let slack = band.rounding_min_slack?;
            let mut scale = rhs.abs();
            if scale.compare(&Dyadic::from_f64(1.0)) == Ordering::Less {
                scale = Dyadic::from_f64(1.0);
            }
            if d.compare(&scale.mul_f64(slack)) == Ordering::Less {
                return None;
            }
        }

        // MIR coefficients in complemented space, times D.
        let mut c_terms: Vec<(usize, Dyadic, Complement)> = Vec::with_capacity(self.terms.len());
        for t in &self.terms {
            let a = &t.coef;
            let c = if t.integral {
                let q = a.floor_div(&delta_d);
                let r = a.minus(&q.mul(&delta_d));
                let mut c = q.mul(&d);
                if r.compare(&r_b) == Ordering::Greater {
                    if past_hi {
                        return None; // past the limit only the rounding cut is derived
                    }
                    c.add(&r.minus(&r_b));
                }
                c
            } else if a.is_negative() {
                if past_hi {
                    return None;
                }
                a.clone()
            } else {
                Dyadic::zero() // positive continuous part relaxed away
            };
            if !c.is_zero() {
                c_terms.push((t.col, c, t.complement));
            }
        }
        if c_terms.is_empty() {
            return None;
        }

        finish_cut(lp, rows, params, c_terms, q_b.mul(&d), &d)
    }

    /// [`mir_cut_with_rows`](Self::mir_cut_with_rows) derived in [`BigRational`]: the reference
    /// the dyadic derivation is checked against.
    #[must_use]
    pub fn mir_cut_with_rows_rational(
        &self,
        lp: &Model,
        rows: Option<&RowView>,
        params: &MirParams,
        band: F0Band,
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
        let rhs = self.rhs.to_rational();
        let beta = scaled(&rhs);
        let f0 = &beta - beta.floor();
        let past_hi = f0 > rat(band.hi);
        if f0 < rat(band.lo) {
            return None;
        }
        let one_minus_f0 = BigRational::from_integer(1.into()) - &f0;
        if past_hi {
            let slack = band.rounding_min_slack?;
            let scale = rhs.abs().max(BigRational::from_integer(1.into()));
            if &one_minus_f0 * rat(delta) < rat(slack) * scale {
                return None;
            }
        }

        // MIR coefficients in complemented space — exact.
        let mut c_terms: Vec<(usize, BigRational, Complement)> =
            Vec::with_capacity(self.terms.len());
        for t in &self.terms {
            let a = scaled(&t.coef.to_rational());
            let c = if t.integral {
                let fl = a.floor();
                let f_j = &a - &fl;
                if f_j > f0 {
                    if past_hi {
                        return None; // past the limit only the rounding cut is derived
                    }
                    fl + (f_j - &f0) / &one_minus_f0
                } else {
                    fl
                }
            } else if a.is_negative() {
                if past_hi {
                    return None;
                }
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
/// The tail every exact cut derivation shares: a cut held in complemented space and multiplied
/// by `d` (`c_terms`, and `rhs_d` the right-hand side times `d`) is un-complemented into original
/// space, each row logical substituted back through its row (`rows`, exact), coefficients below
/// `min_coef` relaxed through their bound, and the result rounded outward ([`round_outward`]).
/// `None` when a logical has no `rows`, the cut empties, or a rejection rule fires.
pub(super) fn finish_cut(
    lp: &Model,
    rows: Option<&RowView>,
    params: &MirParams,
    c_terms: Vec<(usize, Dyadic, Complement)>,
    rhs_d: Dyadic,
    d: &Dyadic,
) -> Option<Cut> {
    // Un-complement into original space and substitute each logical through its row, still
    // times D.
    let n = lp.num_cols();
    if rows.is_none() && c_terms.iter().any(|(col, _, _)| *col >= n) {
        return None;
    }
    let mut rhs_d = rhs_d;
    let mut acc: BTreeMap<usize, Dyadic> = BTreeMap::new();
    for (col, c, complement) in c_terms {
        let signed = match complement {
            Complement::AtLower(l) => {
                rhs_d.add(&c.mul_f64(l));
                c
            }
            Complement::AtUpper(u) => {
                rhs_d.sub(&c.mul_f64(u));
                c.neg()
            }
        };
        if col < n {
            acc.entry(col).or_insert_with(Dyadic::zero).add(&signed);
        } else if let Some(rows) = rows {
            let (cols, vals) = rows.row(col - n);
            for (&j, &a) in cols.iter().zip(vals) {
                acc.entry(j)
                    .or_insert_with(Dyadic::zero)
                    .add_scaled(&signed, a);
            }
        }
    }

    // Coefficients below min_coef (|c| < min_coef ⇔ |c·D| < min_coef·D) relax through their
    // bound; one whose needed bound is infinite refuses the cut.
    let min_coef_d = d.mul_f64(params.min_coef);
    let mut exact: Vec<(usize, Dyadic)> = Vec::with_capacity(acc.len());
    for (col, c) in acc {
        if c.is_zero() {
            continue;
        }
        if c.abs().compare(&min_coef_d) == Ordering::Less {
            let (lo, hi) = (lp.col_lower[col], lp.col_upper[col]);
            let bound = if c.is_positive() { lo } else { hi };
            if !bound.is_finite() {
                return None;
            }
            rhs_d.sub(&c.mul_f64(bound));
            continue;
        }
        exact.push((col, c));
    }
    if exact.is_empty() {
        return None;
    }
    round_outward(lp, params, &exact, rhs_d, d)
}

/// The outward rounding of a cut carried exactly as `Σ c_d·x ≤ rhs_d`, both multiplied by `d > 0`:
/// each coefficient `c_d / d` to the nearest `f64`, directed where the variable's box is open on
/// the unsafe side, the right-hand side absorbing the exact worst-case rounding error over the box
/// and rounded up, then the rejection rules (module docs). The GMI and c-MIR derivations share it.
pub(super) fn round_outward(
    lp: &Model,
    params: &MirParams,
    exact: &[(usize, Dyadic)],
    mut rhs_d: Dyadic,
    d: &Dyadic,
) -> Option<Cut> {
    let mut cols = Vec::with_capacity(exact.len());
    let mut coefs = Vec::with_capacity(exact.len());
    let mut margin_d = Dyadic::zero(); // D · max over the box of Σ (c_f64 − c)·x_j
    for (col, c_d) in exact {
        let (lo, hi) = (lp.col_lower[*col], lp.col_upper[*col]);
        let mut c_f64 = c_d.div_to_f64(d);
        if !c_f64.is_finite() {
            return None;
        }
        let scaled_f64 = |v: f64| Dyadic::from_f64(v).mul(d);
        if !hi.is_finite() {
            let mut steps = 0;
            while scaled_f64(c_f64).compare(c_d) == Ordering::Greater {
                c_f64 = c_f64.next_down();
                steps += 1;
                if steps > 4 {
                    return None;
                }
            }
        } else if !lo.is_finite() {
            let mut steps = 0;
            while scaled_f64(c_f64).compare(c_d) == Ordering::Less {
                c_f64 = c_f64.next_up();
                steps += 1;
                if steps > 4 {
                    return None;
                }
            }
        }
        let err_d = scaled_f64(c_f64).minus(c_d);
        if err_d.is_positive() {
            if !hi.is_finite() {
                return None;
            }
            margin_d.add(&err_d.mul_f64(hi));
        } else if err_d.is_negative() {
            if !lo.is_finite() {
                return None;
            }
            margin_d.add(&err_d.mul_f64(lo));
        }
        if c_f64 != 0.0 {
            cols.push(*col);
            coefs.push(c_f64);
        } else if !c_d.is_zero() {
            return None; // a nonzero exact coefficient rounded to zero: refuse, don't drop
        }
    }
    rhs_d.add(&margin_d);
    let mut rhs = rhs_d.div_to_f64(d);
    if !rhs.is_finite() {
        return None;
    }
    let mut steps = 0;
    while Dyadic::from_f64(rhs).mul(d).compare(&rhs_d) == Ordering::Less {
        rhs = rhs.next_up();
        steps += 1;
        if steps > 8 {
            return None;
        }
    }

    // 7. Rejection rules — refuse, never repair.
    let mut max_a = 0.0f64;
    let mut min_a = f64::INFINITY;
    for &c in &coefs {
        let a = c.abs();
        if a < params.min_coef {
            return None;
        }
        max_a = max_a.max(a);
        min_a = min_a.min(a);
    }
    if max_a == 0.0 || max_a / min_a > params.max_dynamism || rhs.abs() > params.max_rhs {
        return None;
    }
    Some(Cut { cols, coefs, rhs })
}

/// The structural coefficients of a cut that carries row logicals (`col ≥ n`): each logical's
/// coefficient substituted through its row, `s_i = Σ_j A_ij·x_j`, and added to the structural
/// ones — exactly. At divisor 1 every MIR coefficient times `1 − f0` is dyadic (the base row,
/// `f0` and the bounds all are), so the per-nonzero sums run on [`Dyadic`] integers and each
/// column divides by `1 − f0` once. Under another divisor (an aggregated row's c-MIR) the scaled
/// coefficients need not be dyadic, and the sums run in `BigRational` instead — the same exact
/// result, slower.
fn substitute_logicals(
    signed: &[(usize, BigRational)],
    n: usize,
    rows: &RowView,
    one_minus_f0: &BigRational,
) -> Option<BTreeMap<usize, BigRational>> {
    substitute_logicals_dyadic(signed, n, rows, one_minus_f0)
        .or_else(|| Some(substitute_logicals_rational(signed, n, rows)))
}

/// [`substitute_logicals`] in `BigRational`: each structural coefficient summed exactly.
fn substitute_logicals_rational(
    signed: &[(usize, BigRational)],
    n: usize,
    rows: &RowView,
) -> BTreeMap<usize, BigRational> {
    let mut acc: BTreeMap<usize, BigRational> = BTreeMap::new();
    for (col, c) in signed {
        if *col < n {
            *acc.entry(*col).or_insert_with(BigRational::zero) += c;
        } else {
            let (cols, vals) = rows.row(col - n);
            for (&j, &a) in cols.iter().zip(vals) {
                *acc.entry(j).or_insert_with(BigRational::zero) += c * rat(a);
            }
        }
    }
    acc
}

/// [`substitute_logicals`] on [`Dyadic`] integers; `None` when a scaled coefficient is not
/// dyadic.
fn substitute_logicals_dyadic(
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
            slot.add(&scaled);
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
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// A small LP whose first `n_int` columns are integer, boxed as given (the builder is
    /// continuous-only — tests stamp `col_type` after `build`, like the driver fixtures).
    fn boxed_lp(bounds: &[(f64, f64)], n_int: usize) -> Model {
        let mut b = ModelBuilder::new();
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
        let mut b = ModelBuilder::new();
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
            .mir_cut_with_rows(
                &lp,
                Some(&rows),
                &MirParams::default(),
                MirParams::default().cmir_band(),
                1.0,
            )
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

    /// c-MIR's `f0` upper limit is its own: a base row at `f0 = 0.995` yields no c-MIR cut under
    /// a limit below it, yields one under a limit past it, and the GMI band does not move with
    /// it. The row `x − s ≤ 3.99609375` (`f0 = 1 − 2⁻⁸`, so `1/(1 − f0) = 256` is exact) carries
    /// a continuous `s ≥ 0` with a negative coefficient, so its cut takes the `1/(1 − f0)` factor
    /// and the limit binds: `x − 256·s ≤ 3`.
    #[test]
    fn cmir_f0_limit_is_separate_from_the_gmi_band() {
        let lp = boxed_lp(&[(0.0, 5.0), (0.0, 10.0)], 1);
        let base = BaseRow::from_le_row(&lp, &[0, 1], &[1.0, -1.0], 3.99609375, &[3.99609375, 0.0])
            .unwrap();
        // A limit below the row's f0 ≈ 0.9961, set here: the default (0.999) is past it.
        let shipped = MirParams {
            cmir_f0_max: 0.99,
            ..MirParams::default()
        };
        assert!(base.mir_cut_scaled(&lp, &shipped, 1.0).is_none());
        let raised = MirParams {
            cmir_f0_max: 0.999,
            ..MirParams::default()
        };
        let cut = base
            .mir_cut_scaled(&lp, &raised, 1.0)
            .expect("f0 ≈ 0.9961 inside 0.999");
        assert_eq!((cut.coefs.as_slice(), cut.rhs), (&[1.0, -256.0][..], 3.0));
        assert_eq!(raised.gmi_band(), shipped.gmi_band());
        assert!(
            base.mir_cut_with_rows(&lp, None, &raised, raised.gmi_band(), 1.0)
                .is_none()
        );
        // The screen agrees with the derivation on both sides of the limit.
        let x = [3.99609375, 0.0];
        let (cols, coefs) = ([0, 1], [1.0, -1.0]);
        assert!(
            screen_cmir(&lp, &cols, &coefs, 3.99609375, &x, shipped.cmir_band(), 0.0).is_none()
        );
        assert!(screen_cmir(&lp, &cols, &coefs, 3.99609375, &x, raised.cmir_band(), 0.0).is_some());
    }

    /// Past the c-MIR `f0` limit the rounding cut is still derived when no term takes the
    /// `1/(1 − f0)` factor. A sink of demand 2 under arc capacity 3950,
    /// `−3950·y0 − 3950·y1 ≤ −2` on binaries, divided by 3950 has `f0 = 1 − 2/3950 ≈ 0.99949`,
    /// above the default 0.999, and every coefficient is integral: the cut is `y0 + y1 ≥ 1`,
    /// which holds at every integer point of the row. GMI's band admits no such exception.
    #[test]
    fn rounding_cut_past_the_cmir_f0_limit() {
        let lp = boxed_lp(&[(0.0, 1.0), (0.0, 1.0)], 2);
        let params = MirParams::default();
        let (cols, coefs, rhs) = ([0, 1], [-3950.0, -3950.0], -2.0);
        let x = [0.0003, 0.0002];
        let base = BaseRow::from_le_row(&lp, &cols, &coefs, rhs, &x).unwrap();
        let cut = base
            .mir_cut_scaled(&lp, &params, 3950.0)
            .expect("no term takes 1/(1 − f0), so the limit does not apply");
        assert_eq!((cut.coefs.as_slice(), cut.rhs), (&[-1.0, -1.0][..], -1.0));
        for y0 in [0.0, 1.0] {
            for y1 in [0.0, 1.0] {
                let p = [y0, y1];
                if -3950.0 * (y0 + y1) <= rhs {
                    assert!(
                        cut.violation(&p) <= 0.0,
                        "cut excludes the integer point {p:?}"
                    );
                }
            }
        }
        assert!(cut.violation(&x) > 0.0);
        assert!(
            base.mir_cut_with_rows(&lp, None, &params, params.gmi_band(), 3950.0)
                .is_none()
        );
        let (delta, _) = screen_cmir(&lp, &cols, &coefs, rhs, &x, params.cmir_band(), 0.0)
            .expect("the screen admits the rounding cut too");
        assert_eq!(delta, 3950.0);
    }

    /// The rounding past the limit never removes less than the feasibility tolerance. On
    /// integer `x ∈ [0, 5]`, `x ≤ 3 − 2⁻⁴⁰` has `f0 = 1 − 2⁻⁴⁰`: rounding it to `x ≤ 2` would cut
    /// off `x = 3`, which violates the row by `2⁻⁴⁰` and is feasible to the search, so neither
    /// the screen nor the derivation admits it. `x ≤ 3 − 5·10⁻⁴` removes a slack far above the
    /// tolerance, and `x = 3` is infeasible there: the cut `x ≤ 2` is derived.
    #[test]
    fn rounding_past_the_limit_never_removes_less_than_the_tolerance() {
        let lp = boxed_lp(&[(0.0, 5.0)], 1);
        let params = MirParams::default();
        let near = 3.0 - 2f64.powi(-40);
        let base = BaseRow::from_le_row(&lp, &[0], &[1.0], near, &[near]).unwrap();
        assert!(base.mir_cut_scaled(&lp, &params, 1.0).is_none());
        assert!(screen_cmir(&lp, &[0], &[1.0], near, &[near], params.cmir_band(), 0.0).is_none());
        let far = 3.0 - 5e-4;
        let base = BaseRow::from_le_row(&lp, &[0], &[1.0], far, &[far]).unwrap();
        let cut = base
            .mir_cut_scaled(&lp, &params, 1.0)
            .expect("a slack of 5e-4 clears the tolerance");
        assert_eq!((cut.coefs.as_slice(), cut.rhs), (&[1.0][..], 2.0));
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

    /// The complementation step keeps a flip that raises the efficacy: `2.5·y_0 − 2·y_1 + 2·y_2
    /// ≤ 1.25` at `y = (0.5, 0.25, 0.25)` screens 0.045 as complemented; with `y_0` at its other
    /// bound it screens 0.121.
    #[test]
    fn the_complementation_step_keeps_a_flip_that_raises_the_efficacy() {
        let t = |col, a, y| ScreenTerm {
            col,
            a,
            y,
            y_ub: 1.0,
            integral: true,
            upper: false,
        };
        let mut terms = vec![t(0, 2.5, 0.5), t(1, -2.0, 0.25), t(2, 2.0, 0.25)];
        let band = MirParams::default().cmir_band();
        let before = screen_efficacy(&terms, 1.25, 1.0, band).expect("in band");
        let (b, after, flipped) = complement_step(&mut terms, 1.25, 1.0, band, before);
        assert_eq!(flipped, vec![0]);
        assert!(after > before + 0.05, "{before} -> {after}");
        assert!((b - (1.25 - 2.5)).abs() < 1e-12);
    }

    /// A term moved to its other bound exactly still gives a cut valid at every binary point of
    /// the row.
    #[test]
    fn a_flipped_term_gives_a_valid_cut() {
        let lp = boxed_lp(&[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)], 3);
        let (cols, coefs, rhs) = ([0, 1, 2], [2.5, -2.0, 2.0], 1.25);
        let x_star = [0.5, 0.25, 0.25];
        let mut base = BaseRow::from_le_row(&lp, &cols, &coefs, rhs, &x_star).unwrap();
        assert!(base.flip(&lp, 0));
        let cut = base.mir_cut(&lp, &MirParams::default()).expect("in band");
        assert!(cut.violation(&x_star) > 0.0, "{cut:?} does not separate");
        for p in 0..8u32 {
            let x: Vec<f64> = (0..3).map(|j| f64::from((p >> j) & 1)).collect();
            let row: f64 = coefs.iter().zip(&x).map(|(a, v)| a * v).sum();
            if row <= rhs {
                assert!(cut.violation(&x) <= 1e-12, "{cut:?} removes {x:?}");
            }
        }
    }

    /// The cosine of an estimate's `(columns, coefficients)` and a cut's.
    fn cosine_with(cols: &[usize], coefs: &[f64], cut: &Cut) -> f64 {
        let dot: f64 = cols
            .iter()
            .zip(coefs)
            .filter_map(|(j, v)| {
                cut.cols
                    .iter()
                    .position(|k| k == j)
                    .map(|p| v * cut.coefs[p])
            })
            .sum();
        let n1 = coefs.iter().map(|v| v * v).sum::<f64>().sqrt();
        let n2 = cut.coefs.iter().map(|v| v * v).sum::<f64>().sqrt();
        dot / (n1 * n2)
    }

    /// The estimate the selection reads is the cut the exact derivation gives: on random rows
    /// screened as single-row c-MIR, complemented at the nearer bound and taken through the
    /// complementation step, the estimate's coefficients point the exact cut's way and its
    /// efficacy is the exact cut's. Flipped terms, upper complements and continuous terms all
    /// occur.
    #[test]
    fn the_estimate_is_the_exact_cut_of_a_screened_row() {
        let mut seed = 0x2853_u64;
        let mut next = |k: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % k
        };
        let params = MirParams::default();
        let band = params.cmir_band();
        let (mut compared, mut with_flips, mut with_upper) = (0u32, 0u32, 0u32);
        for case in 0..3000 {
            let n = 2 + next(5) as usize;
            let bounds: Vec<(f64, f64)> = (0..n).map(|_| (0.0, (1 + next(4)) as f64)).collect();
            let lp = boxed_lp(&bounds, 1 + next(n as u64) as usize);
            let cols: Vec<usize> = (0..n).collect();
            let coefs: Vec<f64> = (0..n).map(|_| (next(41) as f64 - 20.0) / 4.0).collect();
            let x: Vec<f64> = bounds
                .iter()
                .map(|&(_, u)| u * next(17) as f64 / 16.0)
                .collect();
            let rhs = (next(81) as f64 - 20.0) / 8.0;
            let mut terms = Vec::new();
            let Some((delta, eff, b)) =
                screen_cmir_terms(&lp, &cols, &coefs, rhs, &x, band, 1e-6, &mut terms)
            else {
                continue;
            };
            let (b, _, flips) = complement_step(&mut terms, b, delta, band, eff);
            let mut est = Estimator::new(n);
            let Some(efficacy) = est.estimate(&terms, b, delta, band, None) else {
                continue;
            };
            let Some(mut base) = BaseRow::from_le_row(&lp, &cols, &coefs, rhs, &x) else {
                continue;
            };
            for &col in &flips {
                assert!(base.flip(&lp, col));
            }
            let Some(cut) = base.mir_cut_scaled(&lp, &params, delta) else {
                continue;
            };
            let cos = cosine_with(&est.cols, &est.coefs, &cut);
            assert!(
                cos > 1.0 - 1e-9,
                "case {case}: estimate {:?} {:?} against {cut:?}",
                est.cols,
                est.coefs
            );
            let exact = cut.efficacy(&x);
            assert!(
                (efficacy - exact).abs() <= 1e-6 * exact.abs().max(1.0),
                "case {case}: estimated efficacy {efficacy} against {exact}"
            );
            compared += 1;
            with_flips += u32::from(!flips.is_empty());
            with_upper += u32::from(terms.iter().any(|t| t.upper));
        }
        assert!(compared >= 300, "only {compared} cuts compared");
        assert!(with_flips >= 30, "only {with_flips} with a flipped term");
        assert!(
            with_upper >= 100,
            "only {with_upper} with an upper complement"
        );
    }
}
