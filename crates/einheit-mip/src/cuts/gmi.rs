//! Gomory mixed-integer cuts from the optimal tableau (Gomory 1960), through the shared MIR core.
//!
//! For a basic integer column at a fractional value, row `p` of `B⁻¹[A | −I]` is the identity
//! `Σ_i λ_i·(A_i·x − s_i) = 0` with `λ = B⁻ᵀe_p` — true for every `x`, since `s = A·x`. What
//! makes it a cut source is the bounds of the variables (the columns and the row logicals) and
//! the integrality of some of them: complementing each at its bound and applying the MIR function
//! is exactly the GMI cut (Marchand & Wolsey 2001 show the equivalence), and substituting each
//! logical back through its row gives the cut in the structural columns.
//!
//! `λ` comes from an `f64` factorization of the basis and is inexact. That costs strength, never
//! validity: the structural coefficients `Σ_i λ_i·A_ij` are summed **exactly** for the `λ`
//! actually computed, so the base row is an exact identity whatever `λ` is, and the cut is
//! derived from it exactly and rounded outward like every other MIR cut.
//!
//! **The arithmetic is dyadic.** At divisor 1 every quantity in the derivation is a dyadic
//! rational `m·2^e` once the cut is multiplied by `1 − f0` (the base row, `f0`, the bounds, and
//! every MIR coefficient `c_j·(1 − f0)`), and multiplying an inequality by a positive number
//! leaves it the same inequality. [`gmi_cut`] derives that scaled cut on shifted integers
//! (`Dyadic`) and divides by `1 − f0` only in the correctly rounded conversion of each
//! coefficient to `f64`, so it returns the cut the rational derivation
//! ([`BaseRow::from_combination`] + [`BaseRow::mir_cut_with_rows`]) returns, bit for bit, without
//! a gcd anywhere. The rational derivation stays as its reference ([`Derivation::Rational`]).
//!
//! Each round tries the most fractional basic integer columns, screens every tableau row in
//! `f64` first, and derives exactly only the best-screened rows — the exact aggregation is the
//! expensive part.

use super::RowView;
use super::dyadic::Dyadic;
use super::mir::{
    BaseRow, Complement, Cut, F0Band, MirParams, ScreenTerm, choose_complement, screen_efficacy,
};
use einheit_lp::basis::BasisColumns;
use einheit_lp::solution::BasisStatus;
use einheit_lp::{Basis, Lp, SparseLu};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::time::Instant;

/// Tableau rows tried per round, most fractional basic integer column first. Provisional — not
/// fitted; bounds a round's factorization solves.
const MAX_SOURCE_ROWS: usize = 100;

/// A basic integer column is a source row only while the fractional part of its value lies in
/// `[AWAY, 1 − AWAY]`. Provisional — the scoping's band.
const AWAY: f64 = 0.01;

/// Multipliers below this fraction of the largest `|λ_i|` are dropped. Any `λ` gives a valid
/// identity, so dropping trades strength for sparsity, never validity. Provisional.
const LAMBDA_DROP: f64 = 1e-12;

/// Base-row terms below this fraction of the largest `|coefficient|` are relaxed through their
/// bound — the noise an inexact `λ` leaves on the other basic columns. Provisional.
pub(super) const TINY: f64 = 1e-9;

/// A source row whose exact aggregation would touch more than this many nonzeros is skipped.
/// Provisional; bounds the root's exact-arithmetic work on large models.
const MAX_AGGREGATION_NNZ: usize = 200_000;

/// Which exact arithmetic derives a GMI cut. Both return the same cut, bit for bit; the rational
/// one is the reference the dyadic one is checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Derivation {
    /// Shifted integers throughout ([`gmi_cut`]) — the loop's arithmetic.
    #[default]
    Dyadic,
    /// `BigRational` throughout ([`BaseRow::from_combination`] + [`BaseRow::mir_cut_with_rows`]).
    Rational,
}

/// The basis matrix of `lp` for the basic variables `basic` (structurals `< n`, logicals `n + i`
/// with column `−e_i`), in position order — the view the factorization is built from.
struct Columns<'a> {
    lp: &'a Lp,
    basic: &'a [usize],
}

impl BasisColumns for Columns<'_> {
    fn len(&self) -> usize {
        self.basic.len()
    }

    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        let (lp, v) = (self.lp, self.basic[i]);
        let n = lp.num_cols();
        if v < n {
            for k in lp.col_ptr[v]..lp.col_ptr[v + 1] {
                f(lp.row_idx[k], lp.val[k]);
            }
        } else {
            f(v - n, -1.0);
        }
    }
}

/// Whether every row's logical `s_i = A_i·x` is integral at integer points: every column in the
/// row integer and every coefficient integral.
pub fn integral_rows(lp: &Lp, rows: &RowView) -> Vec<bool> {
    (0..rows.len())
        .map(|i| {
            let (cols, vals) = rows.row(i);
            cols.iter()
                .zip(vals)
                .all(|(&j, &a)| lp.is_integer(j) && a.fract() == 0.0)
        })
        .collect()
}

/// Reusable `f64` buffers of the screen: the dense structural coefficients of one combination,
/// the columns it touched, and the complemented terms.
pub(super) struct Scratch {
    alpha: Vec<f64>,
    seen: Vec<bool>,
    touched: Vec<usize>,
    pub(super) terms: Vec<ScreenTerm>,
}

impl Scratch {
    /// Buffers for combinations over `n` structural columns.
    pub(super) fn new(n: usize) -> Self {
        Scratch {
            alpha: vec![0.0; n],
            seen: vec![false; n],
            touched: Vec::new(),
            terms: Vec::new(),
        }
    }
}

/// The `f64` mirror of [`BaseRow::from_combination`] followed by the MIR screen (`δ = 1`).
/// Returns the screened efficacy — in the combination's own space (logicals included), so it
/// ranks rather than decides; the violation equals the substituted cut's.
#[allow(clippy::too_many_arguments)]
fn screen_combination(
    lp: &Lp,
    rows: &RowView,
    lambda: &[(usize, f64)],
    x_star: &[f64],
    s_star: &[f64],
    row_integral: &[bool],
    band: F0Band,
    sc: &mut Scratch,
) -> Option<f64> {
    let b = combination_terms(lp, rows, lambda, x_star, s_star, row_integral, sc)?;
    screen_efficacy(&sc.terms, b, 1.0, band)
}

/// The `f64` mirror of [`BaseRow::from_combination`]: the same complementation, fixed-term
/// constants and tiny-term relaxation, in plain floating point. Fills `sc.terms` with the
/// complemented terms and returns the complemented right-hand side; `None` when a free variable
/// carries a coefficient that cannot be relaxed away.
pub(super) fn combination_terms(
    lp: &Lp,
    rows: &RowView,
    lambda: &[(usize, f64)],
    x_star: &[f64],
    s_star: &[f64],
    row_integral: &[bool],
    sc: &mut Scratch,
) -> Option<f64> {
    for &(i, l) in lambda {
        let (cols, vals) = rows.row(i);
        for (&j, &a) in cols.iter().zip(vals) {
            if !sc.seen[j] {
                sc.seen[j] = true;
                sc.touched.push(j);
            }
            sc.alpha[j] += l * a;
        }
    }
    let mut max_abs = 0.0f64;
    for &j in &sc.touched {
        max_abs = max_abs.max(sc.alpha[j].abs());
    }
    for &(_, l) in lambda {
        max_abs = max_abs.max(l.abs());
    }
    sc.terms.clear();
    let mut b = 0.0f64;
    let mut ok = true;
    let n = lp.num_cols();
    let structurals = sc.touched.iter().map(|&j| {
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        (j, sc.alpha[j], lo, hi, x_star[j], lp.is_integer(j))
    });
    let logicals = lambda.iter().map(|&(i, l)| {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        (n + i, -l, lo, hi, s_star[i], row_integral[i])
    });
    for (col, a, lo, hi, v, is_int) in structurals.chain(logicals) {
        if a == 0.0 {
            continue;
        }
        if lo == hi {
            b -= a * lo; // a fixed term is a constant, not nothing
            continue;
        }
        if a.abs() <= TINY * max_abs {
            if a > 0.0 && lo.is_finite() {
                b -= a * lo;
                continue;
            }
            if a < 0.0 && hi.is_finite() {
                b -= a * hi;
                continue;
            }
        }
        let Some(c) = choose_complement(lo, hi, v) else {
            ok = false;
            break;
        };
        let (coef, y, bound) = match c {
            Complement::AtLower(l) => {
                b -= a * l;
                (a, v - l, l)
            }
            Complement::AtUpper(u) => {
                b -= a * u;
                (-a, u - v, u)
            }
        };
        sc.terms.push(ScreenTerm {
            col,
            a: coef,
            y: y.max(0.0),
            y_ub: hi - lo,
            integral: is_int && bound.fract() == 0.0,
        });
    }
    for &j in &sc.touched {
        sc.alpha[j] = 0.0;
        sc.seen[j] = false;
    }
    sc.touched.clear();
    if !ok || !b.is_finite() {
        return None;
    }
    Some(b)
}

/// Separate GMI cuts at the optimal point `x_star` of `lp` with basis statement `var_status`
/// (`n + m` long). `rows` are `lp`'s rows. At most `max_cuts` cuts are derived exactly, the
/// best-screened first, and none whose screened efficacy is below `min_efficacy`; work stops at
/// `deadline`. Returns raw candidates for the manager; empty when the basis statement is not
/// square or does not factorize.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn separate_gmi(
    lp: &Lp,
    rows: &RowView,
    x_star: &[f64],
    var_status: &[BasisStatus],
    params: &MirParams,
    min_efficacy: f64,
    max_cuts: usize,
    deadline: Option<Instant>,
    derivation: Derivation,
) -> Vec<Cut> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    if m == 0 || var_status.len() != n + m {
        return Vec::new();
    }
    let basic: Vec<usize> = (0..n + m)
        .filter(|&v| var_status[v] == BasisStatus::Basic)
        .collect();
    if basic.len() != m {
        return Vec::new();
    }
    let mut sources: Vec<(f64, usize)> = basic
        .iter()
        .enumerate()
        .filter_map(|(p, &v)| {
            if v >= n || !lp.is_integer(v) {
                return None;
            }
            let f = x_star[v] - x_star[v].floor();
            (AWAY..=1.0 - AWAY)
                .contains(&f)
                .then_some(((f - 0.5).abs(), p))
        })
        .collect();
    if sources.is_empty() {
        return Vec::new();
    }
    sources.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    sources.truncate(MAX_SOURCE_ROWS);

    let mut lu = SparseLu::new(m);
    if !lu.refactorize(&Columns { lp, basic: &basic }) {
        return Vec::new();
    }
    let mut s_star = vec![0.0f64; m];
    for (i, s) in s_star.iter_mut().enumerate() {
        let (cols, vals) = rows.row(i);
        *s = cols.iter().zip(vals).map(|(&j, &a)| a * x_star[j]).sum();
    }
    let row_integral = integral_rows(lp, rows);

    // Screen every source row; keep (screened efficacy, multipliers) of the promising ones.
    let mut unit = vec![0.0f64; m];
    let mut rho = vec![0.0f64; m];
    let mut sc = Scratch::new(n);
    let mut screened: Vec<(f64, Vec<(usize, f64)>)> = Vec::new();
    for &(_, p) in &sources {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        unit[p] = 1.0;
        lu.btran(&unit, &mut rho);
        unit[p] = 0.0;
        let max_abs = rho.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        if !max_abs.is_finite() || max_abs == 0.0 {
            continue;
        }
        let cut_off = LAMBDA_DROP * max_abs;
        let lambda: Vec<(usize, f64)> = rho
            .iter()
            .enumerate()
            .filter(|&(_, v)| v.abs() > cut_off)
            .map(|(i, &v)| (i, v))
            .collect();
        let work: usize = lambda.iter().map(|&(i, _)| rows.row(i).0.len()).sum();
        if work > MAX_AGGREGATION_NNZ {
            continue;
        }
        if let Some(e) = screen_combination(
            lp,
            rows,
            &lambda,
            x_star,
            &s_star,
            &row_integral,
            params.gmi_band(),
            &mut sc,
        ) && e >= min_efficacy
        {
            screened.push((e, lambda));
        }
    }
    screened.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Exact derivation, best-screened first.
    let mut out = Vec::new();
    for (_, lambda) in screened {
        if out.len() >= max_cuts || deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let cut = match derivation {
            Derivation::Dyadic => gmi_cut(
                lp,
                rows,
                &lambda,
                x_star,
                &s_star,
                &row_integral,
                TINY,
                params,
            ),
            Derivation::Rational => {
                BaseRow::from_combination(lp, rows, &lambda, x_star, &s_star, &row_integral, TINY)
                    .and_then(|base| {
                        base.mir_cut_with_rows(lp, Some(rows), params, params.gmi_band(), 1.0)
                    })
            }
        };
        if let Some(cut) = cut {
            out.push(cut);
        }
    }
    out
}

/// One term of a dyadic GMI base row: the variable (a column `j < n`, or row `i`'s logical as
/// `n + i`), its coefficient in complemented space, how it was complemented, and whether its
/// integrality may be exploited.
struct DyadicTerm {
    col: usize,
    coef: Dyadic,
    complement: Complement,
    integral: bool,
}

/// The GMI cut of the row combination `Σ_i λ_i·(A_i·x − s_i) = 0` at divisor 1, derived exactly on
/// dyadic integers and rounded outward — the same steps, the same rejection rules and the same
/// `f64` result as [`BaseRow::from_combination`] followed by [`BaseRow::mir_cut_with_rows`] (see
/// the module docs), with the cut carried multiplied by `1 − f0` until each coefficient's final
/// correctly rounded division. `None` exactly when the rational derivation yields no cut.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn gmi_cut(
    lp: &Lp,
    rows: &RowView,
    lambda: &[(usize, f64)],
    x_star: &[f64],
    s_star: &[f64],
    row_integral: &[bool],
    tiny: f64,
    params: &MirParams,
) -> Option<Cut> {
    let n = lp.num_cols();

    // 1. The base row, exactly: the structural coefficients Σ_i λ_i·A_ij, the logicals' −λ_i.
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
    // (col, coef, coef as f64, lo, hi, value, integral)
    let mut raw: Vec<(usize, Dyadic, f64, f64, f64, f64, bool)> =
        Vec::with_capacity(alpha.len() + lambda.len());
    for (j, a) in alpha {
        if !a.is_zero() {
            let a_f64 = a.to_f64();
            let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
            raw.push((j, a, a_f64, lo, hi, x_star[j], lp.is_integer(j)));
        }
    }
    for &(i, l) in lambda {
        if l != 0.0 {
            let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
            raw.push((
                n + i,
                Dyadic::from_f64(-l),
                -l,
                lo,
                hi,
                s_star[i],
                row_integral[i],
            ));
        }
    }
    let max_abs = raw.iter().map(|t| t.2.abs()).fold(0.0f64, f64::max);

    // 2. Complement each term at its nearer bound; fixed terms and tiny terms move to the
    //    right-hand side through their bounds.
    let mut terms: Vec<DyadicTerm> = Vec::with_capacity(raw.len());
    let mut b = Dyadic::zero();
    for (col, a, a_f64, lo, hi, value, is_int) in raw {
        if lo == hi {
            b.sub(&a.mul_f64(lo));
            continue;
        }
        if a_f64.abs() <= tiny * max_abs {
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
        terms.push(DyadicTerm {
            col,
            coef,
            complement,
            integral: is_int && bound.fract() == 0.0,
        });
    }

    // 3. The MIR function, every coefficient multiplied by D = 1 − f0.
    let floor_b = b.floor();
    let f0 = b.minus(&floor_b);
    let band = params.gmi_band();
    if f0.compare(&Dyadic::from_f64(band.lo)) == Ordering::Less
        || f0.compare(&Dyadic::from_f64(band.hi)) == Ordering::Greater
    {
        return None;
    }
    let d = Dyadic::from_f64(1.0).minus(&f0);
    let mut scaled: Vec<(usize, Dyadic, Complement)> = Vec::with_capacity(terms.len());
    for t in terms {
        let c = if t.integral {
            let fl = t.coef.floor();
            let f_j = t.coef.minus(&fl);
            let mut c = fl.mul(&d);
            if f_j.compare(&f0) == Ordering::Greater {
                c.add(&f_j.minus(&f0));
            }
            c
        } else if t.coef.is_negative() {
            t.coef
        } else {
            Dyadic::zero() // positive continuous part relaxed away
        };
        if !c.is_zero() {
            scaled.push((t.col, c, t.complement));
        }
    }
    if scaled.is_empty() {
        return None;
    }

    // 4. Un-complement and substitute each logical through its row, still scaled by D.
    let mut rhs_d = floor_b.mul(&d);
    let mut acc: BTreeMap<usize, Dyadic> = BTreeMap::new();
    for (col, c, complement) in scaled {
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
        } else {
            let (cols, vals) = rows.row(col - n);
            for (&j, &a) in cols.iter().zip(vals) {
                acc.entry(j)
                    .or_insert_with(Dyadic::zero)
                    .add_scaled(&signed, a);
            }
        }
    }

    // 5. Coefficients below min_coef (|c| < min_coef ⇔ |c·D| < min_coef·D) relax through their
    //    bound; one whose needed bound is infinite refuses the cut.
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

    // 6. Outward rounding: each coefficient c = c_d / D to the nearest f64 — directed where the
    //    box is open on the unsafe side — and the right-hand side absorbing the exact error.
    let mut cols = Vec::with_capacity(exact.len());
    let mut coefs = Vec::with_capacity(exact.len());
    let mut margin_d = Dyadic::zero(); // D · max over the box of Σ (c_f64 − c)·x_j
    for (col, c_d) in &exact {
        let (lo, hi) = (lp.col_lower[*col], lp.col_upper[*col]);
        let mut c_f64 = c_d.div_to_f64(&d);
        if !c_f64.is_finite() {
            return None;
        }
        let scaled_f64 = |v: f64| Dyadic::from_f64(v).mul(&d);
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
    let mut rhs = rhs_d.div_to_f64(&d);
    if !rhs.is_finite() {
        return None;
    }
    let mut steps = 0;
    while Dyadic::from_f64(rhs).mul(&d).compare(&rhs_d) == Ordering::Less {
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

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{
        Driver, Options as LpOptions, PresolveMode, Sense, Status as LpStatus, VarType,
        solve as lp_solve,
    };
    use einheit_model::LpBuilder;

    /// `B⁻ᵀe_p` from the factorization of the solver's final basis is row `p` of `B⁻¹`: the
    /// tableau row it produces has coefficient 1 on its own basic variable and 0 on every other.
    #[test]
    fn btran_of_a_unit_vector_is_a_tableau_row() {
        let mut b = LpBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 3.0, 0.0, 4.0);
        let y = b.add_var("y", 2.0, 0.0, 4.0);
        let z = b.add_var("z", 1.0, 0.0, 4.0);
        b.add_constraint(
            "r0",
            &[(x, 2.0), (y, 3.0), (z, 1.0)],
            f64::NEG_INFINITY,
            7.5,
        );
        b.add_constraint("r1", &[(x, 1.0), (y, -1.0), (z, 2.0)], -1.0, 3.25);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 3];
        let opts = LpOptions {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..LpOptions::default()
        };
        let sol = lp_solve(&lp, &opts);
        assert_eq!(sol.status, LpStatus::Optimal);
        let (n, m) = (lp.num_cols(), lp.num_rows());
        let basic: Vec<usize> = (0..n + m)
            .filter(|&v| sol.var_status[v] == BasisStatus::Basic)
            .collect();
        assert_eq!(basic.len(), m);
        let mut lu = SparseLu::new(m);
        assert!(lu.refactorize(&Columns {
            lp: &lp,
            basic: &basic
        }));
        let rows = RowView::new(&lp);
        for p in 0..m {
            let mut unit = vec![0.0; m];
            unit[p] = 1.0;
            let mut rho = vec![0.0; m];
            lu.btran(&unit, &mut rho);
            for (q, &v) in basic.iter().enumerate() {
                // the tableau coefficient of basic variable v: ρᵀA_v (structural) or −ρ_i (logical)
                let coef = if v < n {
                    (0..m)
                        .map(|i| {
                            let (cols, vals) = rows.row(i);
                            cols.iter()
                                .zip(vals)
                                .filter(|&(&j, _)| j == v)
                                .map(|(_, &a)| rho[i] * a)
                                .sum::<f64>()
                        })
                        .sum::<f64>()
                } else {
                    -rho[v - n]
                };
                let want = if q == p { 1.0 } else { 0.0 };
                assert!((coef - want).abs() < 1e-12, "row {p}, basic {v}: {coef}");
            }
        }
    }
}
