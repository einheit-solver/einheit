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
//! validity: [`BaseRow::from_combination`] sums the structural coefficients `Σ_i λ_i·A_ij`
//! **exactly** for the `λ` actually computed, so the base row is an exact identity whatever `λ`
//! is, and the cut is derived from it exactly and rounded outward like every other MIR cut.
//!
//! Each round tries the most fractional basic integer columns, screens every tableau row in
//! `f64` first, and derives exactly only the best-screened rows — the exact aggregation is the
//! expensive part.

use super::RowView;
use super::mir::{
    BaseRow, Complement, Cut, MirParams, ScreenTerm, choose_complement, screen_efficacy,
};
use einheit_lp::basis::BasisColumns;
use einheit_lp::solution::BasisStatus;
use einheit_lp::{Basis, Lp, SparseLu};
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
const TINY: f64 = 1e-9;

/// A source row whose exact aggregation would touch more than this many nonzeros is skipped.
/// Provisional; bounds the root's exact-arithmetic work on large models.
const MAX_AGGREGATION_NNZ: usize = 200_000;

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
fn integral_rows(lp: &Lp, rows: &RowView) -> Vec<bool> {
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
struct Scratch {
    alpha: Vec<f64>,
    seen: Vec<bool>,
    touched: Vec<usize>,
    terms: Vec<ScreenTerm>,
}

/// The `f64` mirror of [`BaseRow::from_combination`] followed by the MIR screen (`δ = 1`): the
/// same complementation, fixed-term constants and tiny-term relaxation, in plain floating point.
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
    f0_tau: f64,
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
    let structurals = sc.touched.iter().map(|&j| {
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        (sc.alpha[j], lo, hi, x_star[j], lp.is_integer(j))
    });
    let logicals = lambda.iter().map(|&(i, l)| {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        (-l, lo, hi, s_star[i], row_integral[i])
    });
    for (a, lo, hi, v, is_int) in structurals.chain(logicals) {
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
    screen_efficacy(&sc.terms, b, 1.0, f0_tau)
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
    let mut sc = Scratch {
        alpha: vec![0.0; n],
        seen: vec![false; n],
        touched: Vec::new(),
        terms: Vec::new(),
    };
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
            params.f0_tau,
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
        let Some(base) =
            BaseRow::from_combination(lp, rows, &lambda, x_star, &s_star, &row_integral, TINY)
        else {
            continue;
        };
        if let Some(cut) = base.mir_cut_with_rows(lp, Some(rows), params, 1.0) {
            out.push(cut);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{Driver, LpBuilder, Options, PresolveMode, Sense, Status, VarType, solve};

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
        let opts = Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let sol = solve(&lp, &opts);
        assert_eq!(sol.status, Status::Optimal);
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
